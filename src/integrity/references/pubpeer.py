# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in PubPeer lookup for a paper's own DOI and its cited DOIs.

Off by default (requires `--pubpeer` and cannot be combined with `--offline`). Queries
PubPeer's public publications endpoint in batches, politely rate-limited. A refused request
("429 Too Many Requests") is repeated after a pause; when PubPeer still gives no answer the
paper is reported with a warning, never as having no comments.
"""
from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
from typing import Any

from .. import __version__
from ..links import identifiers
from ..model import Document, Finding, Location, Strength
from ..net import RateGate, open_url, parse_retry_after
from .extract import extract_references

NAME = "pubpeer"
PUBPEER_API = "https://pubpeer.com/v3/publications?devkey=PubPeerExtension"
_GATE = RateGate(rate=1.0, concurrency=1)
_DOI_PREFIX = re.compile(r"(?i)^https?://(?:dx\.)?doi\.org/")
BATCH_SIZE = 50
TRIES = 5
MAX_WAIT = 60.0  # seconds before the same request is sent again, at most


class PubPeerUnavailable(RuntimeError):
    """PubPeer gave no usable answer for some DOIs. `hits` has what the other requests returned."""

    def __init__(self, unanswered: list[str], hits: dict[str, dict[str, Any]], reason: str):
        self.unanswered = unanswered
        self.hits = hits
        n = len(unanswered)
        super().__init__(f"no answer from PubPeer for {n} DOI{'s' if n != 1 else ''}: {reason}")


def _norm_doi(doi: str) -> str:
    return _DOI_PREFIX.sub("", doi.strip()).lower()


def lookup_dois(dois: list[str], *, opener=None, timeout: float = 15.0) -> dict[str, dict[str, Any]]:
    """Query PubPeer for `dois`; returns `{doi_lower: {'id', 'url', 'total_comments', 'title'}}`
    only for DOIs that have at least one PubPeer comment. Raises `PubPeerUnavailable` when a
    request stays unanswered, so that a missing answer cannot be taken for "no comments"."""
    unique = sorted({_norm_doi(d) for d in dois if d and d.strip()})
    if not unique:
        return {}
    fetch = opener or _post_json
    out: dict[str, dict[str, Any]] = {}
    unanswered: list[str] = []
    reason = ""
    for i in range(0, len(unique), BATCH_SIZE):
        chunk = unique[i : i + BATCH_SIZE]
        try:
            data = _ask(fetch, chunk, timeout)
            pubs = data.get("feedbacks") or data.get("publications") or []
            if not isinstance(pubs, list):
                raise ValueError("unexpected answer")
        except (OSError, ValueError, AttributeError, http.client.HTTPException) as exc:
            unanswered += chunk
            reason = str(exc) or type(exc).__name__
            continue
        for item in pubs:
            if not isinstance(item, dict):
                continue
            raw_doi = str(item.get("doi") or item.get("id") or "").strip()
            doi = _norm_doi(raw_doi)
            comments = int(item.get("total_comments") or item.get("comments") or 0)
            if not doi or comments <= 0:
                continue
            url = str(item.get("url") or "").strip()
            if not url and item.get("id"):
                url = f"https://pubpeer.com/publications/{item['id']}"
            out[doi] = {
                "doi": doi,
                "url": url or f"https://pubpeer.com/search?q={doi}",
                "total_comments": comments,
                "title": str(item.get("title") or "").strip(),
            }
    if unanswered:
        raise PubPeerUnavailable(unanswered, out, reason)
    return out


def _ask(fetch, chunk: list[str], timeout: float) -> dict[str, Any]:
    """One request, repeated after a growing pause while PubPeer is busy or unreachable."""
    for attempt in range(TRIES):
        try:
            return fetch(PUBPEER_API, {"dois": chunk}, timeout=timeout)
        except (OSError, http.client.HTTPException) as exc:
            status = exc.code if isinstance(exc, urllib.error.HTTPError) else None
            if attempt == TRIES - 1 or (status is not None and status != 429 and status < 500):
                raise
            headers = exc.headers if isinstance(exc, urllib.error.HTTPError) else None
            wait = parse_retry_after(headers.get("Retry-After") if headers else None, 5.0 * 2 ** attempt)
            time.sleep(min(max(wait, 1.0), MAX_WAIT))
    raise AssertionError("unreachable")


def _post_json(url: str, payload: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "User-Agent": f"integrity/{__version__} (research-integrity screening)",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    with _GATE, open_url(url, headers=headers, timeout=timeout, data=body, https_only=True) as resp:
        raw = resp.read(5 * 1024 * 1024)
    return json.loads(raw.decode("utf-8", errors="replace"))


def check_pubpeer(doc: Document, *, opener=None) -> list[Finding]:
    """Check the paper's own DOI and its cited DOIs against PubPeer."""
    ids = identifiers(doc)
    paper_doi = _norm_doi(ids["doi"]) if ids.get("doi") else None
    refs = extract_references(doc)
    ref_dois = [_norm_doi(r.doi) for r in refs if r.doi]

    all_dois = ([paper_doi] if paper_doi else []) + ref_dois
    if not all_dois:
        return []
    try:
        hits = lookup_dois(all_dois, opener=opener)
    except PubPeerUnavailable as exc:
        hits = exc.hits
        own = " (the paper's own DOI among them)" if paper_doi in exc.unanswered else ""
        doc.warnings.append(f"PubPeer comments not checked for {len(exc.unanswered)} of {len(set(all_dois))} DOIs{own}: {exc}")
    if not hits:
        return []

    findings: list[Finding] = []
    if paper_doi and paper_doi in hits:
        h = hits[paper_doi]
        n = h["total_comments"]
        findings.append(Finding(
            detector=NAME,
            category="pubpeer_comment_on_paper",
            strength=Strength.MODERATE,
            title=f"This paper has {n} PubPeer comment{'s' if n != 1 else ''}",
            evidence=f"DOI {paper_doi}: {n} comment{'s' if n != 1 else ''} ({h['url']})",
            location=Location(section="metadata"),
            explanation="PubPeer carries post-publication peer-review comments on this DOI. Read the thread "
                        "directly: comments range from minor queries to documented image or data issues.",
            details={"doi": paper_doi, "total_comments": n, "url": h["url"]},
        ))

    cited_hits = [hits[d] for d in dict.fromkeys(ref_dois) if d != paper_doi and d in hits]
    if cited_hits:
        findings.append(Finding(
            detector=NAME,
            category="pubpeer_comment_on_reference",
            strength=Strength.WEAK,
            title=f"Cites {len(cited_hits)} work{'s' if len(cited_hits) != 1 else ''} with PubPeer comments",
            evidence=" | ".join(f"{h['doi']} ({h['total_comments']} comments: {h['url']})" for h in cited_hits[:4]),
            location=Location(section="references"),
            explanation="One or more cited DOIs have active PubPeer discussion threads; check whether this "
                        "paper relies on questioned results.",
            details={"references": cited_hits[:20], "total": len(cited_hits)},
        ))
    return findings
