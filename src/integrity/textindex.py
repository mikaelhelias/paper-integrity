# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross-paper text paragraph and numeric-table row fingerprinting inside the review Store.

Uses lightweight deterministic bottom-k MinHash (k=16 over 7-word shingles) for body
paragraphs (>= 40 words) and exact hashes for non-trivial multi-column decimal table rows
(>= 4 decimals, >= 3 distinct values). Standard boilerplate appearing in >= COMMON_WORKS
distinct works is automatically ignored.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from .detectors.statistics import extract_numeric_row
from .model import Document, Finding, Location, Strength
from .textutil import normalize

NAME = "cross_paper_text"
SHINGLE_WORDS = 7
MIN_PARA_WORDS = 40
MINHASH_K = 16
MIN_PARA_OVERLAP = 9  # >= 9/16 shared bottom-k shingles (~0.56 Jaccard)
COMMON_WORKS = 5  # shingles/rows shared by >= this many works are boilerplate
MAX_BLOCKS_PER_PAPER = 250
MAX_MATCHES_PER_PAPER = 20

_WORD = re.compile(r"[a-z0-9]+")
_BOILERPLATE = re.compile(
    r"\b(?:creative\s+commons|all\s+rights\s+reserved|open\s+access\s+article|"
    r"competing\s+interests?|conflicts?\s+of\s+interest|informed\s+consent\s+was\s+obtained|"
    r"ethical\s+approval|helsinki|data\s+availability|author\s+contributions?|"
    r"publisher'?s\s+note|all\s+claims\s+expressed\s+in\s+this\s+article|"
    r"solely\s+those\s+of\s+the\s+authors|any\s+alternative\s+text|"
    r"does\s+not\s+own\s+the\s+copyrights?|international,\s+peer[\-\s]reviewed\s+journal|"
    r"made\s+a\s+significant\s+contribution\s+to\s+the\s+work)\b",
    re.I,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS text_blocks (
    id INTEGER PRIMARY KEY,
    sha256 TEXT NOT NULL,
    work TEXT NOT NULL,
    kind TEXT NOT NULL,
    page INTEGER,
    source TEXT,
    preview TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS text_blocks_sha ON text_blocks(sha256);
CREATE INDEX IF NOT EXISTS text_blocks_work ON text_blocks(work);

CREATE TABLE IF NOT EXISTS text_hashes (
    block_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    h INTEGER NOT NULL,
    work TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS text_hashes_kh ON text_hashes(kind, h);
CREATE INDEX IF NOT EXISTS text_hashes_block ON text_hashes(block_id);

CREATE TABLE IF NOT EXISTS text_matches (
    a TEXT NOT NULL,
    b TEXT NOT NULL,
    kind TEXT NOT NULL,
    overlap REAL NOT NULL,
    a_loc TEXT NOT NULL,
    b_loc TEXT NOT NULL,
    preview TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS text_matches_a ON text_matches(a);
CREATE INDEX IF NOT EXISTS text_matches_b ON text_matches(b);
"""


def _h64(text: str) -> int:
    """Deterministic signed 64-bit integer hash (SQLite INTEGER compatible)."""
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


@dataclass(frozen=True)
class TextFingerprint:
    kind: str  # "paragraph" | "table_row"
    page: int | None
    source: str | None
    preview: str
    hashes: tuple[int, ...]

    def loc_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.page is not None:
            out["page"] = self.page
        if self.source:
            out["source"] = self.source
        return out


def fingerprints(doc: Document) -> list[TextFingerprint]:
    """Extract paragraph MinHash and numeric-table-row fingerprints from body blocks."""
    out: list[TextFingerprint] = []
    seen_rows: set[tuple[str, ...]] = set()
    for block in doc.blocks:
        if len(out) >= MAX_BLOCKS_PER_PAPER:
            break
        if block.section == "references":
            continue
        text = normalize(block.text)
        # 1. Numeric table row fingerprint (filtering out p-value legends and plot axis ticks)
        sig = extract_numeric_row(text)
        if sig is not None and sig not in seen_rows:
            seen_rows.add(sig)
            out.append(TextFingerprint(
                kind="table_row", page=block.page, source=block.source,
                preview=", ".join(sig)[:180], hashes=(_h64("|".join(sig)),),
            ))
        # 2. Paragraph shingle MinHash
        words = _WORD.findall(text.lower())
        if len(words) < MIN_PARA_WORDS or _BOILERPLATE.search(text):
            continue
        shingles = sorted({_h64(" ".join(words[i : i + SHINGLE_WORDS]))
                           for i in range(len(words) - SHINGLE_WORDS + 1)})
        if len(shingles) >= MINHASH_K:
            out.append(TextFingerprint(
                kind="paragraph", page=block.page, source=block.source,
                preview=text[:180], hashes=tuple(shingles[:MINHASH_K]),
            ))
    return out


class TextIndex:
    """SQLite-backed cross-paper text and numeric-table fingerprint index."""

    def __init__(self, db: sqlite3.Connection):
        self._db = db
        self._db.executescript(SCHEMA)

    def linked(self, sha256: str) -> set[str]:
        rows = self._db.execute(
            "SELECT CASE WHEN a = ? THEN b ELSE a END AS other FROM text_matches WHERE a = ? OR b = ?",
            (sha256, sha256, sha256),
        ).fetchall()
        return {r["other"] for r in rows}

    def replace(self, sha256: str, work: str, fps: list[TextFingerprint]) -> set[str]:
        """Replace `sha256`'s text fingerprints, match against other works, return affected other sha256s."""
        previously = self.linked(sha256)
        old_ids = [r["id"] for r in self._db.execute("SELECT id FROM text_blocks WHERE sha256 = ?", (sha256,))]
        if old_ids:
            for i in range(0, len(old_ids), 500):
                chunk = old_ids[i : i + 500]
                ph = ",".join("?" * len(chunk))
                self._db.execute(f"DELETE FROM text_hashes WHERE block_id IN ({ph})", chunk)
            self._db.execute("DELETE FROM text_blocks WHERE sha256 = ?", (sha256,))
        self._db.execute("DELETE FROM text_matches WHERE a = ? OR b = ?", (sha256, sha256))

        if not fps:
            return previously

        # Match incoming fingerprints against existing hashes from other works
        matched_others: set[str] = set()
        new_matches: list[tuple[str, str, str, float, str, str, str]] = []
        seen_pairs: set[tuple[str, str, str]] = set()

        for fp in fps:
            if not fp.hashes:
                continue
            ph = ",".join("?" * len(fp.hashes))
            # Count distinct works per hash to skip common boilerplate
            work_counts = {
                r["h"]: r["n"]
                for r in self._db.execute(
                    f"SELECT h, COUNT(DISTINCT work) AS n FROM text_hashes WHERE kind = ? AND h IN ({ph}) GROUP BY h",
                    (fp.kind, *fp.hashes),
                )
            }
            rare = [h for h in fp.hashes if work_counts.get(h, 0) < COMMON_WORKS]
            if not rare:
                continue
            rph = ",".join("?" * len(rare))
            min_hits = 1 if fp.kind == "table_row" else MIN_PARA_OVERLAP
            rows = self._db.execute(
                f"SELECT b.sha256, b.work, b.page, b.source, b.preview, COUNT(*) AS hits "
                f"FROM text_hashes th JOIN text_blocks b ON b.id = th.block_id "
                f"WHERE th.kind = ? AND th.work != ? AND th.h IN ({rph}) "
                f"GROUP BY th.block_id HAVING COUNT(*) >= ?",
                (fp.kind, work, *rare, min_hits),
            ).fetchall()
            for r in rows:
                other = r["sha256"]
                other_work = r["work"]
                overlap = 1.0 if fp.kind == "table_row" else round(r["hits"] / MINHASH_K, 2)
                # Deduplicate by other work so PDF + JATS of the same paper count once.
                pair_key = (other_work, fp.kind, fp.preview[:60])
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                other_loc = {}
                if r["page"] is not None:
                    other_loc["page"] = r["page"]
                if r["source"]:
                    other_loc["source"] = r["source"]
                new_matches.append((
                    sha256, other, fp.kind, overlap,
                    json.dumps(fp.loc_dict(), ensure_ascii=False),
                    json.dumps(other_loc, ensure_ascii=False),
                    fp.preview,
                ))
                matched_others.add(other)
                if len(new_matches) >= MAX_MATCHES_PER_PAPER:
                    break
            if len(new_matches) >= MAX_MATCHES_PER_PAPER:
                break

        # Insert blocks & hashes for future papers
        for fp in fps:
            bid = self._db.execute(
                "INSERT INTO text_blocks (sha256, work, kind, page, source, preview) VALUES (?,?,?,?,?,?)",
                (sha256, work, fp.kind, fp.page, fp.source, fp.preview),
            ).lastrowid
            self._db.executemany(
                "INSERT INTO text_hashes (block_id, kind, h, work) VALUES (?,?,?,?)",
                [(bid, fp.kind, h, work) for h in fp.hashes],
            )
        if new_matches:
            self._db.executemany(
                "INSERT INTO text_matches (a, b, kind, overlap, a_loc, b_loc, preview) VALUES (?,?,?,?,?,?,?)",
                new_matches,
            )
        return previously | matched_others

    def matches_of(self, sha256: str) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT a, b, kind, overlap, a_loc, b_loc, preview FROM text_matches WHERE a = ? OR b = ?",
            (sha256, sha256),
        ).fetchall()
        out = []
        for r in rows:
            if r["a"] == sha256:
                other, here, there = r["b"], json.loads(r["a_loc"]), json.loads(r["b_loc"])
            else:
                other, here, there = r["a"], json.loads(r["b_loc"]), json.loads(r["a_loc"])
            out.append({
                "other": other, "kind": r["kind"], "overlap": r["overlap"],
                "here": here, "there": there, "preview": r["preview"],
            })
        out.sort(key=lambda m: (m["kind"] != "table_row", -m["overlap"]))
        return out[:MAX_MATCHES_PER_PAPER]


def finding(matches: list[dict[str, Any]], papers: dict[str, dict[str, Any]]) -> Finding | None:
    if not matches:
        return None
    enriched = []
    for m in matches:
        info = papers.get(m["other"]) or {}
        enriched.append({**m, "other_id": info.get("id"), "other_title": info.get("title") or m["other"][:12]})
    n_works = len({m["other"] for m in enriched})
    has_table = any(m["kind"] == "table_row" for m in enriched)
    has_para = any(m["kind"] == "paragraph" for m in enriched)
    what = ("text and numeric tables" if has_table and has_para
            else ("numeric table rows" if has_table else "text passages"))
    strength = Strength.STRONG if (len(enriched) >= 2 or n_works >= 2) else Strength.MODERATE
    first = enriched[0]
    loc = Location.from_dict(first["here"]) if first["here"] else Location()
    ev = "; ".join(
        f"{m['kind'].replace('_', ' ')} shared with \"{m['other_title'][:60]}\" ({int(m['overlap'] * 100)}%): {m['preview'][:80]}"
        for m in enriched[:3]
    )
    return Finding(
        detector=NAME,
        category="text_reuse_across_papers",
        strength=strength,
        title=f"Shared {what} with {n_works} other paper{'s' if n_works != 1 else ''} ({len(enriched)} match{'es' if len(enriched) != 1 else ''})",
        evidence=ev,
        location=loc,
        explanation="Near-identical body paragraphs or multi-column numeric table rows appear in another paper in "
                    "this collection. Check whether this is an earlier preprint/version of the same study, quoted "
                    "methods boilerplate, or undisclosed text/table reuse.",
        details={"matches": enriched, "total": len(enriched), "papers": n_works},
    )
