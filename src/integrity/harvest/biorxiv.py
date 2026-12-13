# SPDX-License-Identifier: AGPL-3.0-or-later
"""bioRxiv and medRxiv harvester using the official Content Detail JSON API."""
from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Iterator

from .model import Work
from .net import Fetcher

API = "https://api.biorxiv.org/details"
_VALID_DOI = re.compile(r"^10\.\d{4,9}/[A-Za-z0-9._-]+$")
_VALID_VER = re.compile(r"^\d{1,3}$")


def search(fetcher: Fetcher, server: str = "biorxiv", query: str | None = None,
           categories: list[str] | None = None, date_from: date | None = None,
           date_to: date | None = None, limit: int = 100) -> Iterator[Work]:
    """Yield preprints from bioRxiv or medRxiv within `[date_from, date_to]`."""
    if server not in ("biorxiv", "medrxiv"):
        raise ValueError(f"unsupported server: {server!r}")
    end = date_to or date.today()
    start = date_from or (end - timedelta(days=30))
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", query or "") if len(w) >= 2]
    cats = [c.strip().lower() for c in (categories or []) if c.strip()]

    cursor = 0
    yielded = 0
    seen: set[str] = set()
    while yielded < limit:
        url = f"{API}/{server}/{start.isoformat()}/{end.isoformat()}/{cursor}/json"
        raw = fetcher.text(url)
        try:
            payload = json.loads(raw)
        except ValueError:
            break
        collection = payload.get("collection") or []
        if not collection:
            break
        for item in collection:
            if not isinstance(item, dict):
                continue
            doi = str(item.get("doi") or "").strip()
            ver = str(item.get("version") or "1").strip()
            if not _VALID_DOI.match(doi) or not _VALID_VER.match(ver) or ".." in doi:
                continue
            key = f"{server}:{doi}v{ver}"
            if key in seen:
                continue
            title = str(item.get("title") or "").strip()
            abstract = str(item.get("abstract") or "").strip()
            item_cat = str(item.get("category") or "").strip().lower()
            if cats and not any(c in item_cat for c in cats):
                continue
            if words:
                hay = f"{title} {abstract}".lower()
                if not all(w in hay for w in words):
                    continue
            seen.add(key)
            ident = f"{doi.replace('/', '_')}v{ver}"
            landing = f"https://www.{server}.org/content/{doi}v{ver}"
            files = {"pdf": f"{landing}.full.pdf"}
            jats = str(item.get("jatsxml") or "").strip()
            if jats.startswith("https://"):
                files["xml"] = jats
            yield Work(
                key=key,
                source=server,
                ident=ident,
                title=title,
                doi=doi,
                published=str(item.get("date") or "") or None,
                licence=str(item.get("license") or "") or None,
                landing=landing,
                files=files,
            )
            yielded += 1
            if yielded >= limit:
                return
        messages = payload.get("messages") or [{}]
        total = int((messages[0] if messages else {}).get("total") or 0)
        cursor += len(collection)
        if cursor >= total or len(collection) == 0:
            break
