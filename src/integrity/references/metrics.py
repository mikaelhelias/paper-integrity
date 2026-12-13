# SPDX-License-Identifier: AGPL-3.0-or-later
"""Open bibliometrics lookup: per-paper citation count and open 2-year journal impact metric.

Uses OpenAlex (CC0 open scholarly metadata) with optional Crossref fallback for paper
citation counts:
- `citation_count`: OpenAlex `cited_by_count` (fallback: Crossref `is-referenced-by-count`).
- `journal_impact_2yr`: OpenAlex Source `summary_stats.2yr_mean_citedness` (open 2-year mean
  citations per work, matching the 2-year Journal Impact Factor definition without relying on
  proprietary Clarivate JIF data).
- `journal_h_index`: OpenAlex Source `summary_stats.h_index`.

Queries are batched (up to 50 DOIs or ISSNs/source IDs per HTTP request) and cached via
`HttpClient` (`lookups.sqlite`). Opt-in only; never called when `--offline` is active.
"""
from __future__ import annotations

import re
import urllib.parse
from typing import Any, Callable, Iterable

from .http import HttpClient

OPENALEX_WORKS = "https://api.openalex.org/works"
OPENALEX_SOURCES = "https://api.openalex.org/sources"
CROSSREF_WORKS = "https://api.crossref.org/works"
BATCH_SIZE = 50

_DOI_PREFIX = re.compile(r"^https?://(?:dx\.)?doi\.org/", re.I)
_ISSN_RE = re.compile(r"^\d{4}-?\d{3}[\dxX]$")


def normalize_doi(doi: str | None) -> str:
    if not doi:
        return ""
    s = _DOI_PREFIX.sub("", str(doi).strip()).strip().rstrip(".,;)")
    return s.lower()


def normalize_issn(issn: str | None) -> str:
    if not issn:
        return ""
    s = str(issn).strip().upper()
    if not _ISSN_RE.match(s):
        return ""
    return s if "-" in s else f"{s[:4]}-{s[4:]}"


def _short_source_id(raw: str | None) -> str:
    if not raw:
        return ""
    s = str(raw).strip()
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    return s.upper() if re.match(r"^S\d+$", s, re.I) else ""


def _parse_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _parse_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return round(float(val), 3)
    except (TypeError, ValueError):
        return None


def _get_json(
    url: str,
    params: dict[str, str] | None,
    *,
    client: HttpClient | None,
    opener: Callable[..., Any] | None,
) -> dict[str, Any] | None:
    if opener is not None:
        full_url = url + (("?" + urllib.parse.urlencode(params)) if params else "")
        res = opener(full_url)
        return res if isinstance(res, dict) else None
    assert client is not None
    resp = client.get(url, params=params)
    if resp.status != 200:
        return None
    data = resp.json()
    return data if isinstance(data, dict) else None


def _extract_source_stats(src: dict[str, Any]) -> tuple[float | None, int | None]:
    stats = src.get("summary_stats") or {}
    if not isinstance(stats, dict):
        return None, None
    return _parse_float(stats.get("2yr_mean_citedness")), _parse_int(stats.get("h_index"))


def _extract_work_institutions(work: dict[str, Any]) -> list[str]:
    """Extract deduplicated standardized institution display names from OpenAlex `authorships`."""
    out: list[str] = []
    seen: set[str] = set()
    for auth in work.get("authorships") or []:
        if not isinstance(auth, dict):
            continue
        for inst in auth.get("institutions") or []:
            if not isinstance(inst, dict):
                continue
            name = str(inst.get("display_name") or "").strip()
            if name and name.lower() not in seen:
                seen.add(name.lower())
                out.append(name)
        if not auth.get("institutions"):
            for raw in auth.get("raw_affiliation_strings") or []:
                txt = str(raw or "").strip()
                if txt and txt.lower() not in seen:
                    seen.add(txt.lower())
                    out.append(txt[:160])
    return out[:6]


def _extract_crossref_institutions(msg: dict[str, Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for auth in msg.get("author") or []:
        if not isinstance(auth, dict):
            continue
        for aff in auth.get("affiliation") or []:
            if not isinstance(aff, dict):
                continue
            name = str(aff.get("name") or "").strip()
            if name and name.lower() not in seen:
                seen.add(name.lower())
                out.append(name[:160])
    return out[:6]


def lookup_bibliometrics(
    dois: Iterable[str],
    *,
    issns: Iterable[str] = (),
    contact: str | None = None,
    openalex_key: str | None = None,
    client: HttpClient | None = None,
    opener: Callable[..., Any] | None = None,
    crossref_fallback: bool = True,
) -> dict[str, dict[str, Any]]:
    """Batch-fetch citation counts and OpenAlex 2-year journal impact metrics.

    Returns a mapping keyed by lowercase DOI (plus `"issn:<XXXX-XXXX>"` entries for any
    requested ISSNs whose journal metrics were resolved). Each value contains:
    `citation_count`, `journal_impact_2yr`, `journal_h_index`, `metrics_source`.
    """
    clean_dois = list(dict.fromkeys(d for raw in dois if (d := normalize_doi(raw))))
    clean_issns = list(dict.fromkeys(i for raw in issns if (i := normalize_issn(raw))))
    if not clean_dois and not clean_issns:
        return {}

    own_client = client is None and opener is None
    if own_client:
        client = HttpClient(contact=contact, openalex_key=openalex_key)

    try:
        results: dict[str, dict[str, Any]] = {}
        doi_source_id: dict[str, str] = {}
        doi_issn: dict[str, str] = {}
        source_ids: list[str] = []
        seen_sids: set[str] = set()
        extra_issns: list[str] = list(clean_issns)
        seen_issns: set[str] = set(clean_issns)

        # 1. Batch OpenAlex Works lookup (up to 50 DOIs per request)
        for offset in range(0, len(clean_dois), BATCH_SIZE):
            chunk = clean_dois[offset : offset + BATCH_SIZE]
            filt = "|".join(f"https://doi.org/{d}" for d in chunk)
            params: dict[str, str] = {
                "filter": f"doi:{filt}",
                "per-page": str(len(chunk)),
                "select": "doi,cited_by_count,primary_location,authorships",
            }
            if client is not None and client.openalex_key:
                params["api_key"] = client.openalex_key
            data = _get_json(OPENALEX_WORKS, params, client=client, opener=opener)
            if not data:
                continue
            for work in data.get("results") or []:
                if not isinstance(work, dict):
                    continue
                d = normalize_doi(work.get("doi"))
                if not d:
                    continue
                cites = _parse_int(work.get("cited_by_count"))
                loc = work.get("primary_location") or {}
                src = (loc.get("source") or {}) if isinstance(loc, dict) else {}
                sid = _short_source_id(src.get("id")) if isinstance(src, dict) else ""
                s_issn = normalize_issn(src.get("issn_l")) if isinstance(src, dict) else ""
                if sid:
                    doi_source_id[d] = sid
                    if sid not in seen_sids:
                        seen_sids.add(sid)
                        source_ids.append(sid)
                if s_issn:
                    doi_issn[d] = s_issn
                    if s_issn not in seen_issns:
                        seen_issns.add(s_issn)
                        extra_issns.append(s_issn)
                insts = _extract_work_institutions(work)
                rec: dict[str, Any] = {
                    "citation_count": cites,
                    "journal_impact_2yr": None,
                    "journal_h_index": None,
                    "metrics_source": "openalex",
                }
                if insts:
                    rec["institutions"] = insts
                results[d] = rec

        # 2. Crossref fallback for DOIs missing citation_count from OpenAlex
        if crossref_fallback:
            missing = [d for d in clean_dois if results.get(d, {}).get("citation_count") is None]
            for d in missing:
                url = f"{CROSSREF_WORKS}/{urllib.parse.quote(d, safe='')}"
                data = _get_json(url, None, client=client, opener=opener)
                msg = (data or {}).get("message") if isinstance(data, dict) else None
                if not isinstance(msg, dict):
                    continue
                cites = _parse_int(msg.get("is-referenced-by-count"))
                cr_issns = msg.get("ISSN") or []
                if isinstance(cr_issns, list):
                    for raw_i in cr_issns:
                        ni = normalize_issn(raw_i)
                        if ni:
                            doi_issn.setdefault(d, ni)
                            if ni not in seen_issns:
                                seen_issns.add(ni)
                                extra_issns.append(ni)
                            break
                cr_insts = _extract_crossref_institutions(msg)
                if cites is not None or cr_insts:
                    entry = results.setdefault(
                        d,
                        {
                            "citation_count": None,
                            "journal_impact_2yr": None,
                            "journal_h_index": None,
                            "metrics_source": "crossref",
                        },
                    )
                    if cites is not None:
                        entry["citation_count"] = cites
                    if cr_insts and not entry.get("institutions"):
                        entry["institutions"] = cr_insts
                    if entry["metrics_source"] == "openalex":
                        entry["metrics_source"] = "openalex+crossref"

        # 3. Batch OpenAlex Sources lookup by Source ID (for 2-year mean citedness & h-index)
        by_sid: dict[str, tuple[float | None, int | None]] = {}
        by_issn: dict[str, tuple[float | None, int | None]] = {}
        for offset in range(0, len(source_ids), BATCH_SIZE):
            chunk = source_ids[offset : offset + BATCH_SIZE]
            params = {
                "filter": f"openalex:{'|'.join(chunk)}",
                "per-page": str(len(chunk)),
                "select": "id,issn_l,issn,summary_stats",
            }
            if client is not None and client.openalex_key:
                params["api_key"] = client.openalex_key
            data = _get_json(OPENALEX_SOURCES, params, client=client, opener=opener)
            if not data:
                continue
            for src in data.get("results") or []:
                if not isinstance(src, dict):
                    continue
                sid = _short_source_id(src.get("id"))
                stats_pair = _extract_source_stats(src)
                if sid:
                    by_sid[sid] = stats_pair
                for raw_i in [src.get("issn_l")] + list(src.get("issn") or []):
                    ni = normalize_issn(raw_i)
                    if ni and ni not in by_issn:
                        by_issn[ni] = stats_pair

        # 4. Batch OpenAlex Sources lookup for any remaining ISSNs not yet resolved
        unresolved_issns = [issn_v for issn_v in extra_issns if issn_v not in by_issn]
        for offset in range(0, len(unresolved_issns), BATCH_SIZE):
            chunk = unresolved_issns[offset : offset + BATCH_SIZE]
            params = {
                "filter": f"issn:{'|'.join(chunk)}",
                "per-page": str(len(chunk)),
                "select": "id,issn_l,issn,summary_stats",
            }
            if client is not None and client.openalex_key:
                params["api_key"] = client.openalex_key
            data = _get_json(OPENALEX_SOURCES, params, client=client, opener=opener)
            if not data:
                continue
            for src in data.get("results") or []:
                if not isinstance(src, dict):
                    continue
                stats_pair = _extract_source_stats(src)
                for raw_i in [src.get("issn_l")] + list(src.get("issn") or []):
                    ni = normalize_issn(raw_i)
                    if ni and ni not in by_issn:
                        by_issn[ni] = stats_pair

        # 5. Attach journal impact metrics to each DOI entry and expose ISSN-keyed entries
        for d in clean_dois:
            sid = doi_source_id.get(d, "")
            ni = doi_issn.get(d, "")
            opt_stats = by_sid.get(sid) or (by_issn.get(ni) if ni else None)
            if opt_stats and (opt_stats[0] is not None or opt_stats[1] is not None):
                entry = results.setdefault(
                    d,
                    {
                        "citation_count": None,
                        "journal_impact_2yr": None,
                        "journal_h_index": None,
                        "metrics_source": "openalex",
                    },
                )
                entry["journal_impact_2yr"] = opt_stats[0]
                entry["journal_h_index"] = opt_stats[1]
                if entry["metrics_source"] == "crossref":
                    entry["metrics_source"] = "openalex+crossref"

        for ni in clean_issns:
            issn_stats = by_issn.get(ni)
            if issn_stats and (issn_stats[0] is not None or issn_stats[1] is not None):
                results[f"issn:{ni}"] = {
                    "citation_count": None,
                    "journal_impact_2yr": issn_stats[0],
                    "journal_h_index": issn_stats[1],
                    "metrics_source": "openalex",
                }
        return results
    finally:
        if own_client and client is not None:
            client.close()
