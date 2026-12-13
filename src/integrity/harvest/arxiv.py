# SPDX-License-Identifier: AGPL-3.0-or-later
"""Find papers on arXiv through its API: by words, categories and submission dates.

Each paper gives two files: the PDF and the LaTeX source (an archive or a single gzipped .tex;
for papers submitted as PDF only, the source is the PDF again).
"""
from __future__ import annotations

import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import date
from typing import Iterator

from .model import Work
from .net import Fetcher

API = "https://export.arxiv.org/api/query"
PAGE = 100
_ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom",
         "os": "http://a9.com/-/spec/opensearch/1.1/"}


_VALID_IDENT = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$", re.I)


def build_query(query: str | None, categories: list[str], date_from: date | None, date_to: date | None) -> str:
    """An arXiv search_query. Plain words are all required; text containing ':' is passed as
    arXiv query syntax ("ti:transformer AND abs:maize")."""
    parts = []
    if query:
        if ":" in query:
            parts.append(f"({query})")
        else:
            words = re.findall(r"[\w\-]+", query)
            if words:
                parts.append(" AND ".join(f"all:{w}" for w in words))
    if categories:
        parts.append("(" + " OR ".join(f"cat:{c}" for c in categories) + ")")
    if date_from or date_to:
        lo = (date_from or date(1991, 1, 1)).strftime("%Y%m%d") + "0000"
        hi = (date_to or date.today()).strftime("%Y%m%d") + "2359"
        parts.append(f"submittedDate:[{lo} TO {hi}]")
    if not parts:
        raise ValueError("give words to search for, a category or a date range")
    return " AND ".join(parts)


def search(fetcher: Fetcher, query: str | None = None, categories: list[str] | None = None,
           date_from: date | None = None, date_to: date | None = None, limit: int = 100) -> Iterator[Work]:
    """Works matching the query, newest first, at most `limit`."""
    q = build_query(query, categories or [], date_from, date_to)
    start = 0
    while start < limit:
        params = {"search_query": q, "start": start, "max_results": min(PAGE, limit - start),
                  "sortBy": "submittedDate", "sortOrder": "descending"}
        try:
            root = ET.fromstring(fetcher.text(API + "?" + urllib.parse.urlencode(params)))
        except ET.ParseError:
            return
        entries = root.findall("a:entry", _ATOM)
        for entry in entries:
            work = _work(entry)
            if work:
                yield work
        try:
            total = int(root.findtext("os:totalResults", "0", _ATOM) or 0)
        except ValueError:
            total = 0
        start += len(entries)
        if not entries or start >= total:
            return


def _work(entry: ET.Element) -> Work | None:
    entry_id = (entry.findtext("a:id", "", _ATOM) or "").strip()
    m = re.search(r"abs/(.+)$", entry_id)
    if not m or "api/errors" in entry_id:
        return None
    ident = m.group(1).strip()
    if ".." in ident or not _VALID_IDENT.fullmatch(ident):
        return None
    title = re.sub(r"\s+", " ", entry.findtext("a:title", "", _ATOM) or "").strip()
    return Work(
        key=f"arxiv:{ident}",
        source="arxiv",
        ident=ident,
        title=title,
        doi=entry.findtext("arxiv:doi", None, _ATOM),
        published=(entry.findtext("a:published", "", _ATOM) or "")[:10] or None,
        landing=f"https://arxiv.org/abs/{ident}",
        files={"pdf": f"https://export.arxiv.org/pdf/{ident}", "source": f"https://export.arxiv.org/e-print/{ident}"},
    )
