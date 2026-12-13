# SPDX-License-Identifier: AGPL-3.0-or-later
"""Find open-access articles in PubMed Central.

The NCBI search (E-utilities) gives PMC IDs; each article version is a folder in the public
PMC bucket with the JATS XML, a metadata file and, when the licence permits, the PDF.
"""
from __future__ import annotations

import json
import re
import urllib.parse
from datetime import date
from typing import Iterator

from .model import Work
from .net import Fetcher, FetchFailed

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com/"
PAGE = 200
OPEN = "(open_access[Filter] OR author_manuscript[Filter])"


def build_term(query: str | None, date_from: date | None, date_to: date | None) -> str:
    """An NCBI search term limited to the open-access articles in the bucket; dates are the
    dates the articles were added to PMC."""
    parts = [f"({query})" if query else "all[sb]", OPEN]
    if date_from or date_to:
        lo = (date_from or date(1990, 1, 1)).strftime("%Y/%m/%d")
        hi = (date_to or date.today()).strftime("%Y/%m/%d")
        parts.append(f"{lo}:{hi}[pmcrdat]")
    return " AND ".join(parts)


def search(fetcher: Fetcher, query: str | None = None, date_from: date | None = None,
           date_to: date | None = None, limit: int = 100, include_supplements: bool = False) -> Iterator[Work]:
    term = build_term(query, date_from, date_to)
    start = 0
    while start < limit:
        params = {"db": "pmc", "term": term, "retstart": start, "retmax": min(PAGE, limit - start), "format": "json"}
        try:
            raw = fetcher.text(ESEARCH + "?" + urllib.parse.urlencode(params))
            result = json.loads(raw).get("esearchresult") or {}
        except (FetchFailed, ValueError):
            return
        ids = result.get("idlist") or []
        for pmc_number in ids:
            try:
                work = article(fetcher, f"PMC{pmc_number}", include_supplements=include_supplements)
            except (FetchFailed, ValueError):
                continue
            if work:
                yield work
        start += len(ids)
        if not ids or start >= int(result.get("count") or 0):
            return


def _https(s3_url: str) -> str | None:
    if "pmc-oa-opendata/" not in s3_url:
        return None
    return BUCKET + s3_url.split("pmc-oa-opendata/", 1)[1].split("?", 1)[0]


MAX_SUPPLEMENTS = 10
_SUPP_SUFFIXES = (".pdf", ".docx", ".xlsx", ".csv", ".tsv")


def _list_supplements(fetcher: Fetcher, folder: str) -> dict[str, str]:
    """Find supplementary PDF/DOCX/XLSX/CSV/TSV files inside an article's PMC S3 folder."""
    try:
        listing = fetcher.text(BUCKET + "?" + urllib.parse.urlencode({"list-type": 2, "prefix": f"{folder}/"}))
    except FetchFailed:
        return {}
    main_pdf = f"{folder}.pdf".lower()
    out: dict[str, str] = {}
    for key in re.findall(r"<Key>([^<]+)</Key>", listing):
        if "/" not in key:
            continue
        name = key.split("/", 1)[1]
        if "/" in name or name.lower() == main_pdf or not name.lower().endswith(_SUPP_SUFFIXES):
            continue
        idx = len(out) + 1
        out[f"supplement_{idx}:{name}"] = BUCKET + urllib.parse.quote(key, safe="/")
        if len(out) >= MAX_SUPPLEMENTS:
            break
    return out


def article(fetcher: Fetcher, pmcid: str, include_supplements: bool = False) -> Work | None:
    """The latest version of an article in the bucket, or None if it is not there."""
    try:
        listing = fetcher.text(BUCKET + "?" + urllib.parse.urlencode({"list-type": 2, "prefix": f"{pmcid}.", "delimiter": "/"}))
    except FetchFailed:
        return None
    versions = re.findall(rf"<Prefix>({re.escape(pmcid)}\.(\d+))/</Prefix>", listing)
    if not versions:
        return None
    folder = max(versions, key=lambda v: int(v[1]))[0]
    try:
        meta = json.loads(fetcher.text(f"{BUCKET}{folder}/{folder}.json"))
    except (FetchFailed, ValueError):
        return None
    files = {}
    if meta.get("xml_url"):
        u = _https(meta["xml_url"])
        if u:
            files["xml"] = u
    if meta.get("pdf_url"):
        u = _https(meta["pdf_url"])
        if u:
            files["pdf"] = u
    if include_supplements:
        files.update(_list_supplements(fetcher, folder))
    if not files:
        return None
    return Work(
        key=f"pmc:{folder}",
        source="pmc",
        ident=folder,
        title=meta.get("title") or "",
        doi=meta.get("doi"),
        published=None,
        licence=meta.get("license_code"),
        landing=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
        files=files,
    )
