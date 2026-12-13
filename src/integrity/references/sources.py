# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lookups in bibliographic services. Each returns `Candidate` records or None."""
from __future__ import annotations

import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass


@dataclass
class Candidate:
    title: str
    first_author: str | None
    year: int | None
    doi: str | None
    source: str
    kind: str | None = None
    retracted: bool | None = None
    volume: str | None = None
    first_page: str | None = None
    expression_of_concern: bool | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


class LookupFailed(Exception):
    """A service could not be reached or failed; the answer is unknown (not 'not found')."""


def _get(client, url: str, params: dict | None = None):
    """A response that is a definite answer (200, or 400/404 'no such record'); anything else
    (rate limits, server errors, bot checks, network failure) raises LookupFailed."""
    r = client.get(url, params)
    if r.status not in (200, 400, 404):
        raise LookupFailed(f"{url.split('?')[0]}: status {r.status}")
    return r


_DOI_PREFIX = re.compile(r"(?i)^https?://(?:dx\.)?doi\.org/")


def _q(doi: str) -> str:
    # Percent-encode path-traversal segments (`..`, `%`, `?`, `#`) while preserving standard DOI punctuation.
    parts = [urllib.parse.quote(seg, safe="()") for seg in doi.split("/")]
    if any(seg in (".", "..") for seg in doi.split("/")):
        return urllib.parse.quote(doi, safe="").replace("..", "%2E%2E")
    return "/".join(parts)


def _json_or_fail(r, label: str):
    """Parse JSON from an HTTP 200 response, raising LookupFailed on non-JSON (WAF/HTML error page)."""
    data = r.json()
    if data is None:
        raise LookupFailed(f"{label}: non-JSON HTTP 200 response")
    return data


# Crossref ---------------------------------------------------------------------------

CROSSREF = "https://api.crossref.org/works"
_CR_SELECT = "DOI,title,author,issued,type,volume,page,update-to"


def _first_page(page: str | None) -> str | None:
    if not page:
        return None
    m = re.match(r"[A-Za-z]?\d+", str(page).strip())
    return m.group(0) if m else None


def _crossref_item(item: dict) -> Candidate | None:
    titles = item.get("title") or []
    if not titles:
        return None
    authors = item.get("author") or []
    first = authors[0].get("family") or authors[0].get("name") if authors else None
    parts = (item.get("issued") or {}).get("date-parts") or [[None]]
    year = parts[0][0] if parts and parts[0] else None
    updates = item.get("update-to") or []
    eoc = any(
        isinstance(u, dict) and "expression" in str(u.get("type") or "").lower() and "concern" in str(u.get("type") or "").lower()
        for u in updates
    ) or str(titles[0]).strip().lower().startswith("expression of concern")
    return Candidate(titles[0], first, year, item.get("DOI"), "crossref", item.get("type"),
                     volume=str(item["volume"]) if item.get("volume") else None,
                     first_page=_first_page(item.get("page")),
                     expression_of_concern=True if eoc else None)


def crossref_doi(client, doi: str) -> Candidate | None:
    r = _get(client, f"{CROSSREF}/{_q(doi)}")
    if r.status != 200:
        return None
    data = _json_or_fail(r, "crossref")
    return _crossref_item(data.get("message") or {})


def crossref_dois(client, dois: list[str], per_request: int = 40) -> dict[str, Candidate | None]:
    """Records for many DOIs, several per request (keys are lower-case DOIs; None = no record).
    DOIs that cannot be put in a filter (they contain a comma) are left out for single lookups."""
    out: dict[str, Candidate | None] = {}
    usable = sorted({d.lower() for d in dois if d and "," not in d})
    for i in range(0, len(usable), per_request):
        chunk = usable[i : i + per_request]
        r = _get(client, CROSSREF, {"filter": ",".join(f"doi:{d}" for d in chunk), "rows": len(chunk), "select": _CR_SELECT})
        if r.status != 200:
            continue
        data = _json_or_fail(r, "crossref")
        for d in chunk:
            out[d] = None
        items = ((data.get("message") or {}).get("items")) or []
        for item in items:
            cand = _crossref_item(item)
            if cand and cand.doi:
                out[cand.doi.lower()] = cand
    return out


def crossref_search(client, text: str, rows: int = 5) -> list[Candidate]:
    r = _get(client, CROSSREF, {"query.bibliographic": text[:500], "rows": rows, "select": _CR_SELECT})
    if r.status != 200:
        return []
    data = _json_or_fail(r, "crossref")
    items = (data.get("message") or {}).get("items") or []
    return [c for c in (_crossref_item(i) for i in items) if c]


# OpenAlex ---------------------------------------------------------------------------

OPENALEX = "https://api.openalex.org/works"
_OA_SELECT = "id,doi,display_name,authorships,publication_year,is_retracted,type,biblio"


def _openalex_item(item: dict) -> Candidate | None:
    title = item.get("display_name")
    if not title:
        return None
    authorships = item.get("authorships") or []
    first = None
    if authorships:
        name = (authorships[0].get("author") or {}).get("display_name") or ""
        first = name.split()[-1] if name.split() else None
    doi = _DOI_PREFIX.sub("", item.get("doi") or "") or None
    biblio = item.get("biblio") or {}
    return Candidate(title, first, item.get("publication_year"), doi, "openalex", item.get("type"), item.get("is_retracted"),
                     volume=biblio.get("volume"), first_page=_first_page(biblio.get("first_page")))


def openalex_doi(client, doi: str) -> Candidate | None:
    r = _get(client, f"{OPENALEX}/doi:{_q(doi)}", {"select": _OA_SELECT})
    if r.status != 200:
        return None
    return _openalex_item(_json_or_fail(r, "openalex"))


def openalex_search(client, title: str, rows: int = 5) -> list[Candidate]:
    clean = re.sub(r"[,:|!?()\[\]{}\"'*]", " ", title)
    clean = re.sub(r"\s+", " ", clean).strip()[:300]
    if len(clean) < 10:
        return []
    r = _get(client, OPENALEX, {"filter": f"title.search:{clean}", "per-page": rows, "select": _OA_SELECT})
    if r.status != 200:
        return []
    data = _json_or_fail(r, "openalex")
    return [c for c in (_openalex_item(i) for i in data.get("results") or []) if c]


def openalex_retracted(client, dois: list[str]) -> dict[str, bool]:
    """Retraction status for many DOIs, 50 per request."""
    out: dict[str, bool] = {}
    for i in range(0, len(dois), 50):
        chunk = [d for d in dois[i : i + 50] if "|" not in d and "," not in d]
        if not chunk:
            continue
        r = _get(client, OPENALEX, {"filter": "doi:" + "|".join(chunk), "per-page": 50, "select": "doi,is_retracted"})
        data = r.json() if r.status == 200 else None
        for item in (data or {}).get("results") or []:
            doi = _DOI_PREFIX.sub("", item.get("doi") or "").lower()
            if doi:
                out[doi] = bool(item.get("is_retracted"))
    return out


# arXiv -------------------------------------------------------------------------------

ARXIV = "https://export.arxiv.org/api/query"
_ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def arxiv_ids(client, ids: list[str]) -> dict[str, Candidate | None]:
    """Records for arXiv identifiers (without version); None for identifiers that do not exist."""
    out: dict[str, Candidate | None] = {}
    for i in range(0, len(ids), 50):
        chunk = ids[i : i + 50]
        r = _get(client, ARXIV, {"id_list": ",".join(chunk), "max_results": len(chunk)})
        if r.status != 200:
            raise LookupFailed(f"arXiv id_list returned HTTP {r.status}")
        try:
            root = ET.fromstring(r.body)
        except ET.ParseError as exc:
            raise LookupFailed(f"arXiv returned invalid XML: {exc}") from exc
        for aid in chunk:
            out[aid.lower()] = None
        for entry in root.findall("a:entry", _ATOM):
            entry_id = (entry.findtext("a:id", "", _ATOM) or "").strip()
            title = re.sub(r"\s+", " ", entry.findtext("a:title", "", _ATOM) or "").strip()
            if "api/errors" in entry_id or not title or title.lower() == "error":
                continue
            m = re.search(r"abs/(.+?)(v\d+)?$", entry_id)
            if not m:
                continue
            author = entry.find("a:author/a:name", _ATOM)
            parts = (author.text or "").split() if author is not None else []
            first = parts[-1] if parts else None
            published = entry.findtext("a:published", "", _ATOM)
            year = int(published[:4]) if published[:4].isdigit() else None
            doi = entry.findtext("arxiv:doi", None, _ATOM)
            out[m.group(1).lower()] = Candidate(title, first, year, doi, "arxiv", "preprint")
    return out


# Words arXiv's search index leaves out; a term like ti:with can never match.
_ARXIV_STOP = {"a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
               "no", "not", "of", "on", "or", "such", "that", "the", "their", "then", "there", "these", "they",
               "this", "to", "was", "will", "with", "via", "from", "using", "its", "can", "do", "does"}


def arxiv_search(client, title: str, rows: int = 5) -> list[Candidate]:
    """arXiv records whose titles contain the title's words."""
    words = _arxiv_words(title)
    if len(words) < 3:
        return []
    query = " AND ".join(f"ti:{w}" for w in words)
    r = _get(client, ARXIV, {"search_query": query, "max_results": rows})
    return _arxiv_entries(r.body) if r.status == 200 else []


def _arxiv_words(title: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z]{3,}", title) if w.lower() not in _ARXIV_STOP][:10]


def arxiv_words_batch(client, titles: dict[int, str], per_request: int = 5) -> dict[int, list[Candidate]]:
    """Word searches (every title word, in any order) for several references per request: the
    last resort for titles that the exact-title search and Crossref did not find."""
    out: dict[int, list[Candidate]] = {}
    groups = [(key, words) for key, t in titles.items() if len(words := _arxiv_words(t)) >= 3]
    for i in range(0, len(groups), per_request):
        chunk = groups[i : i + per_request]
        query = " OR ".join("(" + " AND ".join(f"ti:{w}" for w in words) + ")" for _, words in chunk)
        r = _get(client, ARXIV, {"search_query": query, "max_results": 20 * len(chunk)})
        found = _arxiv_entries(r.body) if r.status == 200 else []
        for key, _ in chunk:
            out[key] = found
    return out


def _arxiv_phrase(title: str) -> str | None:
    words = re.findall(r"[A-Za-z0-9]+", title.lower())
    return " ".join(words[:20]) if len(words) >= 3 else None


def arxiv_title_batch(client, titles: dict[int, str], per_request: int = 8) -> dict[int, list[Candidate]]:
    """Exact-title searches for many references, several per request (arXiv allows one request
    every three seconds). Exact phrases match few records, so each title's own record comes back
    among the results; every reference in a request gets that request's records to match against."""
    out: dict[int, list[Candidate]] = {}
    phrases = [(key, p) for key, t in titles.items() if (p := _arxiv_phrase(t))]
    for i in range(0, len(phrases), per_request):
        chunk = phrases[i : i + per_request]
        query = " OR ".join(f'ti:"{p}"' for _, p in chunk)
        r = _get(client, ARXIV, {"search_query": query, "max_results": 6 * len(chunk)})
        found = _arxiv_entries(r.body) if r.status == 200 else []
        for key, _ in chunk:
            out[key] = found
    return out


def _arxiv_entries(body: str) -> list[Candidate]:
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return []
    out = []
    for entry in root.findall("a:entry", _ATOM):
        entry_id = (entry.findtext("a:id", "", _ATOM) or "").strip()
        found_title = re.sub(r"\s+", " ", entry.findtext("a:title", "", _ATOM) or "").strip()
        if "api/errors" in entry_id or not found_title:
            continue
        author = entry.find("a:author/a:name", _ATOM)
        parts = (author.text or "").split() if author is not None else []
        first = parts[-1] if parts else None
        published = entry.findtext("a:published", "", _ATOM)
        year = int(published[:4]) if published[:4].isdigit() else None
        out.append(Candidate(found_title, first, year, entry.findtext("arxiv:doi", None, _ATOM), "arxiv", "preprint"))
    return out


# doi.org and PubMed --------------------------------------------------------------------

def doi_exists(client, doi: str) -> bool | None:
    """True/False from the DOI handle system; None when it cannot be reached."""
    try:
        r = _get(client, f"https://doi.org/api/handles/{_q(doi)}")
    except LookupFailed:
        return None
    if r.status == 404:
        return False
    data = r.json()
    if data is None:
        return None
    return data.get("responseCode") == 1


PUBMED = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


def pubmed_ids(client, pmids: list[str]) -> dict[str, Candidate | None]:
    out: dict[str, Candidate | None] = {}
    for i in range(0, len(pmids), 100):
        chunk = pmids[i : i + 100]
        r = _get(client, PUBMED, {"db": "pubmed", "id": ",".join(chunk), "retmode": "json"})
        if r.status != 200:
            raise LookupFailed(f"PubMed esummary returned HTTP {r.status}")
        payload = _json_or_fail(r, "pubmed")
        data = payload.get("result")
        if not isinstance(data, dict):
            raise LookupFailed("PubMed esummary returned no result")
        for pmid in chunk:
            item = data.get(pmid)
            if not item or item.get("error") or not item.get("title"):
                out[pmid] = None
                continue
            authors = item.get("authors") or []
            name_parts = (authors[0].get("name") or "").split() if authors else []
            first = name_parts[0] if name_parts else None
            year = int(item["pubdate"][:4]) if str(item.get("pubdate", ""))[:4].isdigit() else None
            doi = next((a.get("value") for a in item.get("articleids") or [] if a.get("idtype") == "doi"), None)
            out[pmid] = Candidate(item["title"], first, year, doi, "pubmed")
    return out
