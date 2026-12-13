# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross-paper PDF/document provenance clustering inside the review Store.

Flags distinct, unrelated works that share the exact same non-generic PDF `/Author`
metadata string when that metadata author does NOT appear in the paper's own visible
author block (a shared external manuscript-preparation or template fingerprint).
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from .links import identifiers
from .model import Document, Finding, Location, Strength
from .textutil import normalize

NAME = "cross_paper_provenance"
COMMON_AUTHORS = 25  # if a single publisher/system string hits >= 25 works, treat as generic

_GENERIC_AUTHORS = frozenset({
    "user", "admin", "administrator", "author", "authors", "owner", "guest", "default",
    "test", "staff", "student", "researcher", "scientist", "editor", "editorial",
    "anonymous", "unknown", "none", "null", "pc", "laptop", "desktop", "workstation",
    "windows", "microsoft", "apple", "mac", "macbook", "dell", "lenovo", "asus", "acer",
    "springer", "elsevier", "wiley", "mdpi", "frontiers", "nature", "taylor", "francis",
    "ieee", "acm", "arxiv", "pubmed", "hindawi", "sage", "oxford", "cambridge", "plos",
    "adobe", "latex", "tex", "pdftex", "xetex", "luatex", "overleaf", "libreoffice",
})
_WORD = re.compile(r"[a-z]{3,}")

SCHEMA = """
CREATE TABLE IF NOT EXISTS provenance_meta (
    sha256 TEXT PRIMARY KEY,
    work TEXT NOT NULL,
    author_key TEXT NOT NULL,
    author_raw TEXT NOT NULL,
    in_visible INTEGER NOT NULL,
    title_tokens TEXT NOT NULL,
    doi_prefix TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS provenance_author ON provenance_meta(author_key);
CREATE INDEX IF NOT EXISTS provenance_work ON provenance_meta(work);
"""


@dataclass(frozen=True)
class ProvenanceRecord:
    author_key: str
    author_raw: str
    in_visible: bool
    title_tokens: tuple[str, ...]
    doi_prefix: str = ""


def _doi_prefix(doi: str | None) -> str:
    if not doi or "/" not in doi:
        return ""
    return doi.split("/", 1)[0].strip().lower()


def extract_provenance(doc: Document) -> ProvenanceRecord | None:
    """Extract normalized non-generic PDF/DOCX metadata author and whether it matches visible authors."""
    raw = (doc.metadata or {}).get("author")
    if not raw or not isinstance(raw, str):
        return None
    cleaned = normalize(raw).strip()
    if len(cleaned) < 4 or len(cleaned) > 80:
        return None
    low = cleaned.lower()
    words = _WORD.findall(low)
    if not words or low in _GENERIC_AUTHORS or all(w in _GENERIC_AUTHORS for w in words):
        return None
    # Check whether any distinctive token (>= 4 chars) of metadata author appears in visible front matter
    front = " ".join(
        normalize(b.text).lower()
        for b in doc.blocks[:8]
        if (b.page or 1) <= 1 and b.section != "references"
    )
    if doc.title:
        front = normalize(doc.title).lower() + " " + front
    sig_tokens = [w for w in words if len(w) >= 4 and w not in _GENERIC_AUTHORS] or words
    in_visible = any(tok in front for tok in sig_tokens)
    title_toks = tuple(sorted(set(_WORD.findall(normalize(doc.title or "").lower()))))
    doi = identifiers(doc).get("doi")
    return ProvenanceRecord(
        author_key=re.sub(r"\s+", " ", low),
        author_raw=cleaned,
        in_visible=in_visible,
        title_tokens=title_toks,
        doi_prefix=_doi_prefix(doi),
    )


def _title_overlap(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


class ProvenanceIndex:
    """SQLite-backed cross-paper metadata author clustering."""

    def __init__(self, db: sqlite3.Connection):
        self._db = db
        self._db.executescript(SCHEMA)
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(provenance_meta)").fetchall()}
        if "doi_prefix" not in cols:
            self._db.execute("ALTER TABLE provenance_meta ADD COLUMN doi_prefix TEXT NOT NULL DEFAULT ''")

    def linked(self, sha256: str) -> set[str]:
        row = self._db.execute("SELECT author_key, work FROM provenance_meta WHERE sha256 = ?", (sha256,)).fetchone()
        if row is None:
            return set()
        others = self._db.execute(
            "SELECT sha256 FROM provenance_meta WHERE author_key = ? AND work != ?",
            (row["author_key"], row["work"]),
        ).fetchall()
        return {r["sha256"] for r in others}

    def replace(self, sha256: str, work: str, rec: ProvenanceRecord | None) -> set[str]:
        prev = self.linked(sha256)
        self._db.execute("DELETE FROM provenance_meta WHERE sha256 = ?", (sha256,))
        if rec is None:
            return prev
        self._db.execute(
            "INSERT INTO provenance_meta (sha256, work, author_key, author_raw, in_visible, title_tokens, doi_prefix) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                sha256,
                work,
                rec.author_key,
                rec.author_raw,
                1 if rec.in_visible else 0,
                " ".join(rec.title_tokens),
                rec.doi_prefix,
            ),
        )
        return prev | self.linked(sha256)

    def cluster_of(self, sha256: str) -> dict[str, Any] | None:
        """Return hidden-author provenance cluster for `sha256`, or None if benign/unique."""
        row = self._db.execute(
            "SELECT work, author_key, author_raw, in_visible, title_tokens, doi_prefix "
            "FROM provenance_meta WHERE sha256 = ?",
            (sha256,),
        ).fetchone()
        if row is None or row["in_visible"]:
            return None  # visible author matches metadata: normal researcher writing multiple papers
        peers = self._db.execute(
            "SELECT sha256, work, in_visible, title_tokens, doi_prefix "
            "FROM provenance_meta WHERE author_key = ? AND work != ?",
            (row["author_key"], row["work"]),
        ).fetchall()
        if not peers or len({p["work"] for p in peers}) >= COMMON_AUTHORS:
            return None
        my_toks = tuple(row["title_tokens"].split())
        unrelated_by_work: dict[str, tuple[str, str]] = {}
        for p in peers:
            if p["in_visible"]:
                continue
            p_toks = tuple(p["title_tokens"].split())
            if _title_overlap(my_toks, p_toks) >= 0.45:
                continue  # likely another version / follow-up of the same paper
            unrelated_by_work.setdefault(p["work"], (p["sha256"], p["doi_prefix"] or ""))
        if not unrelated_by_work:
            return None
        # Ignore single-publisher PDF typesetters/production staff:
        # when >= 2 works in the cluster carry DOIs and all share one DOI registrant prefix,
        # the shared metadata author reflects a journal/publisher typesetter, not cross-publisher reuse.
        prefixes = [p for p in [row["doi_prefix"] or "", *(v[1] for v in unrelated_by_work.values())] if p]
        if len(prefixes) >= 2 and len(set(prefixes)) == 1:
            return None
        return {
            "author": row["author_raw"],
            "others": sorted(v[0] for v in unrelated_by_work.values()),
        }


def finding(cluster: dict[str, Any] | None, papers: dict[str, dict[str, Any]]) -> Finding | None:
    if not cluster or not cluster.get("others"):
        return None
    others = [
        {"sha256": sha, "id": (papers.get(sha) or {}).get("id"),
         "title": (papers.get(sha) or {}).get("title") or sha[:12]}
        for sha in cluster["others"]
    ]
    n = len(others)
    strength = Strength.STRONG if n >= 2 else Strength.MODERATE
    author = cluster["author"]
    return Finding(
        detector=NAME,
        category="provenance_cluster",
        strength=strength,
        title=f"Hidden file metadata author '{author}' shared with {n} other unrelated paper{'s' if n != 1 else ''}",
        evidence=f"Metadata author '{author}' (absent from visible authors) also appears on: "
                 + "; ".join(f'"{o["title"][:60]}"' for o in others[:4]),
        location=Location(section="metadata"),
        explanation="Multiple unrelated papers in this collection share the exact same non-generic PDF/document "
                    "author metadata value, and that name does not appear among the papers' visible authors. "
                    "This can reflect a shared editorial template, converter, or third-party manuscript preparation.",
        details={"metadata_author": author, "others": others, "total_others": n},
    )
