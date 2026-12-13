# SPDX-License-Identifier: AGPL-3.0-or-later
"""Journal ISSN harvester via the OpenAlex Works API (open-access PDFs for any journal)."""
from __future__ import annotations

import json
import os
import re
import urllib.parse
from datetime import date
from typing import Iterator

from ..net import validate_url
from .model import Work
from .net import Fetcher

OPENALEX_WORKS = "https://api.openalex.org/works"
_ISSN_RE = re.compile(r"^\d{4}-\d{3}[\dXx]$")
_VALID_OA = re.compile(r"^W\d+$")


def _pdf_url(item: dict) -> str | None:
    for loc in (item.get("best_oa_location"), item.get("primary_location"), *(item.get("locations") or [])):
        if not isinstance(loc, dict):
            continue
        url = loc.get("pdf_url")
        if isinstance(url, str) and url.startswith(("https://", "http://")):
            try:
                validate_url(url)
                return url
            except ValueError:
                continue
    oa = (item.get("open_access") or {}).get("oa_url")
    if isinstance(oa, str) and oa.lower().endswith(".pdf") and oa.startswith(("https://", "http://")):
        try:
            validate_url(oa)
            return oa
        except ValueError:
            pass
    return None


def search(fetcher: Fetcher, issn: str, query: str | None = None,
           date_from: date | None = None, date_to: date | None = None,
           limit: int = 100) -> Iterator[Work]:
    """Yield open-access works published in the journal matching `issn`."""
    issn_clean = issn.strip().upper()
    if not _ISSN_RE.match(issn_clean):
        raise ValueError(f"invalid ISSN (expected NNNN-NNNX): {issn!r}")
    yield from open_access(fetcher, f"primary_location.source.issn:{issn_clean}", f"issn:{issn_clean}",
                           f"issn_{issn_clean}", query, date_from, date_to, limit)


def open_access(fetcher: Fetcher, scope: str, key_prefix: str, source: str, query: str | None = None,
                date_from: date | None = None, date_to: date | None = None,
                limit: int = 100) -> Iterator[Work]:
    """Yield the open-access works with a PDF that match an OpenAlex filter (`scope`)."""
    filters = [scope, "open_access.is_oa:true"]
    if date_from is not None:
        filters.append(f"from_publication_date:{date_from.isoformat()}")
    if date_to is not None:
        filters.append(f"to_publication_date:{date_to.isoformat()}")

    # Cursor paging needs a key; numbered pages reach the first 10,000 results without one.
    api_key = os.environ.get("INTEGRITY_OPENALEX_KEY") or None
    per_page = 100 if limit >= 100 else max(25, limit)
    cursor: str | None = "*"
    page = 1
    yielded = 0
    seen: set[str] = set()
    while yielded < limit and cursor:
        params: dict[str, str] = {
            "filter": ",".join(filters),
            "per-page": str(per_page),
            "select": "id,doi,title,publication_date,open_access,best_oa_location,primary_location,locations",
        }
        if api_key:
            params.update(cursor=cursor, api_key=api_key)
        elif page > 1:
            params["page"] = str(page)
        if query and query.strip():
            params["search"] = query.strip()
        url = f"{OPENALEX_WORKS}?{urllib.parse.urlencode(params)}"
        raw = fetcher.text(url)
        try:
            payload = json.loads(raw)
        except ValueError:
            break
        results = payload.get("results") or []
        if not results:
            break
        for item in results:
            if not isinstance(item, dict):
                continue
            pdf = _pdf_url(item)
            if not pdf:
                continue
            oa_id = str(item.get("id") or "").rsplit("/", 1)[-1]
            if not _VALID_OA.match(oa_id):
                continue
            key = f"{key_prefix}:{oa_id}"
            if key in seen:
                continue
            seen.add(key)
            raw_doi = str(item.get("doi") or "").strip()
            doi = re.sub(r"(?i)^https?://(?:dx\.)?doi\.org/", "", raw_doi) if raw_doi else None
            best_oa = item.get("best_oa_location") or {}
            yield Work(
                key=key,
                source=source,
                ident=oa_id,
                title=str(item.get("title") or "").strip(),
                doi=doi or None,
                published=str(item.get("publication_date") or "") or None,
                licence=str(best_oa.get("license") or "") or None,
                landing=str(best_oa.get("landing_page_url") or item.get("id") or "") or None,
                files={"pdf": pdf},
            )
            yielded += 1
            if yielded >= limit:
                return
        page += 1
        if api_key:
            cursor = (payload.get("meta") or {}).get("next_cursor")
        elif len(results) < per_page or page * per_page > 10_000:
            cursor = None
