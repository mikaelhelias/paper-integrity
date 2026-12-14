# SPDX-License-Identifier: AGPL-3.0-or-later
"""SQLite store for checked papers and reviewers' verdicts on their findings."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .links import paper_link

VERDICTS = ("confirmed", "benign", "false_positive")
PRIORITY_RANK = {"high": 3, "medium": 2, "low": 1, "none": 0}
STRENGTH_RANK = {"strong": 3, "moderate": 2, "weak": 1, "info": 0}


def finding_kinds(findings: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per finding category: the strongest strength, how many findings, and how many items they
    list (image pairs, passages, occurrences, references), for the review queue's filters."""
    out: dict[str, dict[str, Any]] = {}
    for f in findings:
        kind = out.setdefault(f["category"], {"strength": f["strength"], "findings": 0, "items": 0})
        if STRENGTH_RANK.get(f["strength"], 0) > STRENGTH_RANK.get(kind["strength"], 0):
            kind["strength"] = f["strength"]
        kind["findings"] += 1
        d = f.get("details") or {}
        raw_items = (
            d.get("total_pairs")
            or d.get("total")
            or d.get("pairs")
            or d.get("passages")
            or d.get("occurrences")
            or d.get("references")
            or d.get("lines")
        )
        items = raw_items if isinstance(raw_items, int) else (len(raw_items) if raw_items else 0)
        kind["items"] += items or 1
    return out

_SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    sha256 TEXT,
    title TEXT,
    format TEXT,
    priority TEXT,
    report TEXT NOT NULL,
    checked_at REAL NOT NULL,
    finding_keys TEXT,
    kinds TEXT,
    link TEXT,
    refs_checked INTEGER,
    citation_count INTEGER,
    journal_impact_2yr REAL,
    triage_meta TEXT,
    institutions TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS papers_sha ON papers(sha256);
CREATE TABLE IF NOT EXISTS verdicts (
    paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    finding_key TEXT NOT NULL,
    verdict TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL,
    PRIMARY KEY (paper_id, finding_key)
);
CREATE TABLE IF NOT EXISTS jobs (
    key TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    work TEXT NOT NULL,
    batch TEXT,
    status TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    attempts INTEGER NOT NULL DEFAULT 0,
    added REAL NOT NULL,
    updated REAL NOT NULL
);
"""
_SUMMARY_COLS = (
    ("finding_keys", "TEXT"),
    ("kinds", "TEXT"),
    ("link", "TEXT"),
    ("refs_checked", "INTEGER"),
    ("citation_count", "INTEGER"),
    ("journal_impact_2yr", "REAL"),
    ("triage_meta", "TEXT"),
    ("institutions", "TEXT"),
)
JOB_RETRIES = 3


def _report_metrics(report: dict[str, Any]) -> tuple[int | None, float | None]:
    """Extract optional paper citation count and 2-year journal impact metric from a report."""
    work = report.get("work") or {}
    paper = report.get("paper") or {}
    raw_cites = work.get("citation_count")
    if raw_cites is None:
        raw_cites = paper.get("citation_count")
    cites: int | None = None
    if raw_cites is not None and not isinstance(raw_cites, bool):
        try:
            cites = int(raw_cites)
        except (TypeError, ValueError):
            cites = None
    raw_jif = work.get("journal_impact_2yr")
    if raw_jif is None:
        raw_jif = paper.get("journal_impact_2yr")
    jif: float | None = None
    if raw_jif is not None and not isinstance(raw_jif, bool):
        try:
            jif = round(float(raw_jif), 3)
        except (TypeError, ValueError):
            jif = None
    return cites, jif


def _triage_meta(report: dict[str, Any]) -> dict[str, Any]:
    """Compact triage summary for instant queue filtering without loading report JSON."""
    findings = report.get("findings") or []
    op = report.get("second_opinion") if isinstance(report.get("second_opinion"), dict) else None
    op_prio = op.get("priority") if op and op.get("status") == "ok" else None
    allowed_only = bool(findings) and all(
        f.get("strength") == "info"
        or bool(((f.get("details") or {}).get("reuse_summary") or {}).get("all_allowed_reuse"))
        for f in findings
    )
    needs_review = sum(
        1 for f in findings
        if f.get("strength") != "info"
        and not bool(((f.get("details") or {}).get("reuse_summary") or {}).get("all_allowed_reuse"))
    )
    return {
        "needs_review": needs_review,
        "allowed_only": allowed_only,
        "opinion_priority": op_prio,
    }


def _report_institutions(report: dict[str, Any]) -> str | None:
    """Extract optional author institution(s) string from a report's work or paper metadata."""
    work = report.get("work") or {}
    paper = report.get("paper") or {}
    raw = work.get("institutions") or paper.get("institutions")
    if isinstance(raw, list):
        vals = [str(x).strip() for x in raw if str(x or "").strip()]
        return "; ".join(vals[:6]) if vals else None
    if isinstance(raw, str):
        s = raw.strip()
        return s or None
    return None


def _summary_fields(
    report: dict[str, Any], path: str
) -> tuple[str, str, str | None, int, int | None, float | None, str, str | None]:
    """Precomputed queue-list fields so `/api/papers` never parses full report JSON blobs."""
    findings = report.get("findings") or []
    keys = [finding_key(f) for f in findings]
    kinds = finding_kinds(findings)
    link = paper_link(report, path)
    refs_checked = 1 if (report.get("references") or {}).get("checked") else 0
    citation_count, journal_impact_2yr = _report_metrics(report)
    tmeta = json.dumps(_triage_meta(report), ensure_ascii=False)
    institutions = _report_institutions(report)
    return (
        json.dumps(keys, ensure_ascii=False),
        json.dumps(kinds, ensure_ascii=False),
        link,
        refs_checked,
        citation_count,
        journal_impact_2yr,
        tmeta,
        institutions,
    )


def finding_key(finding: dict[str, Any]) -> str:
    """Stable identifier of a finding, so a verdict survives re-checking the same paper."""
    basis = json.dumps(
        [finding.get("detector"), finding.get("category"), finding.get("location"), (finding.get("evidence") or "")[:300]],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha1(basis.encode("utf-8")).hexdigest()[:16]


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        # one connection for every thread of the review server: reads take the lock too, since
        # statements running at once on a shared connection can return each other's rows
        self._lock = threading.RLock()
        # One paper's panels at a time: each comparison must see the panels committed before it,
        # or two papers indexed at once would miss each other.
        self._panel_lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = NORMAL")
        self._db.execute("PRAGMA busy_timeout = 5000")
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)
        existing = {r["name"] for r in self._db.execute("PRAGMA table_info(papers)").fetchall()}
        for col, col_type in _SUMMARY_COLS:
            if col not in existing:
                self._db.execute(f"ALTER TABLE papers ADD COLUMN {col} {col_type}")
        self._db.commit()
        self._panels = None
        self._texts = None
        self._provenance = None
        self._backgrounds = None
        self._parts = None
        self._approvals = None
        self._values = None

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # Harvest jobs -------------------------------------------------------------------
    # status: queued -> running -> done | failed (retried up to JOB_RETRIES times)

    def add_jobs(self, works: list[dict[str, Any]], batch: str) -> int:
        """Queue works not seen before; returns how many were new."""
        now = time.time()
        with self._lock:
            before = self._db.total_changes
            self._db.executemany(
                "INSERT OR IGNORE INTO jobs (key, source, work, batch, status, added, updated) VALUES (?,?,?,?,?,?,?)",
                [(w["key"], w["source"], json.dumps(w, ensure_ascii=False), batch, "queued", now, now) for w in works])
            self._db.commit()
            return self._db.total_changes - before

    def pending_jobs(self) -> list[dict[str, Any]]:
        """Works still to fetch and check, oldest first ('running' ones were interrupted)."""
        with self._lock:
            rows = self._db.execute(
                "SELECT work FROM jobs WHERE status IN ('queued', 'running') OR (status = 'failed' AND attempts < ?) "
                "ORDER BY added, key", (JOB_RETRIES,)).fetchall()
        return [json.loads(r["work"]) for r in rows]

    def set_job(self, key: str, status: str, note: str = "") -> None:
        with self._lock:
            self._db.execute(
                "UPDATE jobs SET status = ?, note = ?, updated = ?, attempts = attempts + ? WHERE key = ?",
                (status, note, time.time(), 1 if status == "failed" else 0, key))
            self._db.commit()

    def job_counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute("SELECT status, count(*) AS n FROM jobs GROUP BY status").fetchall()
        return {r["status"]: r["n"] for r in rows}

    # Papers -------------------------------------------------------------------------

    def has(self, sha256: str | None) -> bool:
        if not sha256:
            return False
        with self._lock:
            return self._db.execute("SELECT 1 FROM papers WHERE sha256 = ?", (sha256,)).fetchone() is not None

    def references_checked(self, sha256: str | None) -> bool:
        """Whether the stored report of this file already includes the reference check."""
        if not sha256:
            return False
        with self._lock:
            row = self._db.execute("SELECT refs_checked, report FROM papers WHERE sha256 = ?", (sha256,)).fetchone()
        if not row:
            return False
        if row["refs_checked"] is not None:
            return bool(row["refs_checked"])
        return bool((json.loads(row["report"]).get("references") or {}).get("checked"))

    def exists(self, paper_id: int) -> bool:
        with self._lock:
            return self._db.execute("SELECT 1 FROM papers WHERE id = ?", (paper_id,)).fetchone() is not None

    def add_report(self, report: dict[str, Any], merge: bool = False) -> int:
        """Insert a report, or replace the report of the same file (same SHA-256); verdicts are kept.
        With `merge`, a report from some of the tools updates the stored one: those tools' findings
        are replaced, the others' stay. Images it shares with other papers of the collection are
        added to it, and to theirs."""
        f = report["file"]
        with self._lock:
            with self._db:
                if merge and f.get("sha256"):
                    old = self._db.execute("SELECT report FROM papers WHERE sha256 = ?", (f["sha256"],)).fetchone()
                    if old:
                        from .check import merge_reports

                        report = merge_reports(json.loads(old["report"]), report)
                if f.get("sha256"):
                    report = self._with_shared_images(report, f["sha256"])
                    report = self._with_shared_text(report, f["sha256"])
                    report = self._with_shared_values(report, f["sha256"])
                    report = self._with_provenance_cluster(report, f["sha256"])
                    report = self._with_shared_background(report, f["sha256"])
                    report = self._with_approvals(report, f["sha256"])
                fkeys, kinds, link, refs_checked, citation_count, journal_impact_2yr, tmeta, institutions = _summary_fields(report, f["path"])
                values = (f["path"], f.get("sha256"), report["paper"].get("title"), f.get("format"), report["priority"],
                          json.dumps(report, ensure_ascii=False), time.time(), fkeys, kinds, link, refs_checked,
                          citation_count, journal_impact_2yr, tmeta, institutions)
                row = (self._db.execute("SELECT id, title FROM papers WHERE sha256 = ?", (f.get("sha256"),)).fetchone()
                       if f.get("sha256") else None)
                if row:
                    self._db.execute(
                        "UPDATE papers SET path=?, sha256=?, title=?, format=?, priority=?, report=?, checked_at=?, "
                        "finding_keys=?, kinds=?, link=?, refs_checked=?, citation_count=?, journal_impact_2yr=?, "
                        "triage_meta=?, institutions=? WHERE id=?",
                        values + (row["id"],),
                    )
                    paper_id = row["id"]
                    title_changed = row["title"] != report["paper"].get("title")
                else:
                    paper_id = self._db.execute(
                        "INSERT INTO papers (path, sha256, title, format, priority, report, checked_at, "
                        "finding_keys, kinds, link, refs_checked, citation_count, journal_impact_2yr, triage_meta, institutions) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        values,
                    ).lastrowid
                    title_changed = True
                if f.get("sha256") and title_changed:
                    linked = (
                        self._panel_index().linked(f["sha256"])
                        | self._text_index().linked(f["sha256"])
                        | self._value_index().linked(f["sha256"])
                        | self._provenance_index().linked(f["sha256"])
                    )
                    self._approval_index().mark_linked(f["sha256"])
                    for other in linked:  # they name this paper: id and title
                        self._refresh(other)
        return int(paper_id)

    # Images shared between papers -----------------------------------------------------

    def _panel_index(self):
        if self._panels is None:
            from .images.panelindex import PanelIndex

            self._panels = PanelIndex(self._db)
        return self._panels

    def _text_index(self):
        if self._texts is None:
            from .textindex import TextIndex

            self._texts = TextIndex(self._db)
        return self._texts

    def index_text(self, sha256: str, fps: list, work: str) -> None:
        """Compare a paper's paragraph/table fingerprints with others in the collection."""
        with self._lock:
            with self._db:
                changed = self._text_index().replace(sha256, work, fps)
                for other in changed:
                    self._refresh(other)

    def _value_index(self):
        if self._values is None:
            from .valueindex import ValueIndex

            self._values = ValueIndex(self._db)
        return self._values

    def index_values(self, sha256: str, paper, work: str) -> None:
        """Compare the measured values a paper reports with those of the others in the collection."""
        with self._lock:
            with self._db:
                for other in self._value_index().replace(sha256, work, paper):
                    self._refresh(other)

    def _provenance_index(self):
        if self._provenance is None:
            from .provenanceindex import ProvenanceIndex

            self._provenance = ProvenanceIndex(self._db)
        return self._provenance

    def index_provenance(self, sha256: str, rec, work: str) -> None:
        """Index document metadata author for cross-paper provenance clustering."""
        with self._lock:
            with self._db:
                changed = self._provenance_index().replace(sha256, work, rec)
                for other in changed:
                    self._refresh(other)

    def _approval_index(self):
        if self._approvals is None:
            from .approvals import ApprovalIndex

            self._approvals = ApprovalIndex(self._db)
        return self._approvals

    def index_approvals(self, sha256: str, paper, work: str) -> None:
        """Keep a paper's ethics approval and trial registration numbers for comparison. The stored
        reports giving the same numbers are updated by `refresh_approvals`, once for all."""
        with self._lock:
            with self._db:
                self._approval_index().replace(sha256, work, paper)

    def refresh_approvals(self) -> int:
        """Bring the reports of papers sharing a number with a newly added one up to date."""
        with self._lock:
            with self._db:
                stale = self._approval_index().take_stale()
                for sha256 in stale:
                    self._refresh(sha256)
        return len(stale)

    def look_up_approvals(self, client, progress=None, limit: int | None = None) -> dict[str, Any]:
        """Look up, once each, the collection's approval and registration numbers that have no recent
        lookup, and bring the reports giving them up to date. At most `limit` approval numbers are
        looked up, those given by most papers of the collection first. Stops after three requests in
        a row without an answer; the rest are looked up the next time."""
        from .references.approval_lookup import LookupUnavailable, look_up

        with self._lock:
            every = self._approval_index().to_look_up()
        trials = [w for w in every if w[1].kind == "trial"]
        waiting = trials + [w for w in every if w[1].kind != "trial"][:limit]
        done = failed = in_a_row = 0
        reason = ""
        for n, (_sha, record, paper) in enumerate(waiting, start=1):
            try:
                data = look_up(client, record, paper)
            except LookupUnavailable as exc:
                failed, in_a_row, reason = failed + 1, in_a_row + 1, str(exc)
                if in_a_row >= 3:
                    break
                continue
            in_a_row = 0
            done += 1
            with self._lock:
                with self._db:
                    index = self._approval_index()
                    index.save_lookup(record, paper.places, data)
                    for holder in index.holders(record.key):
                        self._refresh(holder)
            if progress:
                progress(n, len(waiting))
        return {"numbers": len(waiting), "looked_up": done, "unanswered": len(waiting) - done, "reason": reason,
                "left": len(every) - len(waiting)}

    def _with_approvals(self, report: dict[str, Any], sha256: str) -> dict[str, Any]:
        from . import approvals
        from .check import regrade
        from .model import Finding

        index = self._approval_index()
        kept = [f for f in report["findings"] if f.get("detector") != approvals.NAME]
        paper = index.paper(sha256)
        if paper is None:  # numbers not read here: a report copied from another collection keeps what it says
            return report
        peers = {r.key: index.peers(sha256, r) for r in paper.records if r.kind != "trial"}
        others = sorted({o["sha256"] for found in peers.values() for o in found[:20]})
        papers: dict[str, dict[str, Any]] = {}
        if others:
            for row in self._db.execute(
                f"SELECT sha256, id, title FROM papers WHERE sha256 IN ({','.join('?' * len(others))})", others
            ):
                papers[row["sha256"]] = {"id": row["id"], "title": row["title"]}
        found = approvals.findings(paper, peers, index.lookups(sha256), papers)
        if not found and len(kept) == len(report["findings"]):
            return report
        for f in found:
            f.tool = "study-approvals"
        return regrade(report, [Finding.from_dict(f) for f in kept] + found)

    def _background_index(self):
        if self._backgrounds is None:
            from .images.backgroundindex import BackgroundIndex

            self._backgrounds = BackgroundIndex(self._db)
        return self._backgrounds

    def index_backgrounds(self, sha256: str, items: list, work: str) -> None:
        """Compare a document's blot backgrounds with those of the collection and keep them. The
        stored reports they concern are updated by `refresh_backgrounds`, once for all."""
        with self._lock:
            with self._db:
                self._background_index().replace(sha256, work, items)

    def refresh_backgrounds(self) -> int:
        """Bring the reports of documents whose shared backgrounds changed up to date."""
        with self._lock:
            with self._db:
                stale = self._background_index().take_stale()
                for sha256 in stale:
                    self._refresh(sha256)
        return len(stale)

    def _with_shared_background(self, report: dict[str, Any], sha256: str) -> dict[str, Any]:
        from .check import regrade
        from .images import backgroundindex
        from .model import Finding

        kept = [f for f in report["findings"] if f.get("detector") != backgroundindex.NAME]
        shared = self._background_index().shared_by(sha256)
        if len(kept) == len(report["findings"]) and not shared:
            return report
        others = sorted({p["sha256"] for p in shared["pairs"]}) if shared else []
        papers = {row["sha256"]: {"id": row["id"], "title": row["title"], "format": row["format"]}
                  for row in self._db.execute(
                      f"SELECT sha256, id, title, format FROM papers WHERE sha256 IN ({','.join('?' * len(others))})", others)}
        found = backgroundindex.finding(shared, sha256, papers)
        if found is not None:
            found.tool = "shared-blot-backgrounds"
        return regrade(report, [Finding.from_dict(f) for f in kept] + ([found] if found else []))

    def index_panels(self, sha256: str, panels: list, work: str) -> None:
        """Compare a paper's image panels with those of the collection and keep them for later papers;
        the stored reports of papers it shares images with are updated. Papers are indexed one at a
        time; the heavy CPU verification runs outside the DB lock so concurrent HTTP requests are not
        stalled."""
        with self._panel_lock:
            self._index_panels(sha256, panels, work)

    def _index_panels(self, sha256: str, panels: list, work: str) -> None:
        from .images.panelindex import find_candidate_hits, verify_hits

        if panels:
            with self._lock:
                index = self._panel_index()
                rows, stored_hashes, stored_thumbs, stored_scales, n_stored = index.snapshot_view()
            hits = find_candidate_hits(
                panels, rows,
                stored_hashes=stored_hashes,
                stored_thumbs=stored_thumbs,
                stored_scales=stored_scales,
                exclude_work=work,
                n_stored=n_stored,
            )
            # A document checked again, perhaps under another group, is not compared with its own copy.
            hits = [h for h in hits if rows[h[1]][1] != sha256]
            if hits:
                cand_ids = {rows[r][0] for _, r, _ in hits}
                with self._lock:
                    idx = self._panel_index()
                    predecoded, raw_blobs = idx.fetch_details_cached(cand_ids)
                    presift = idx.fetch_sift_cached(cand_ids)
                newly_decoded: dict[int, tuple] = {}
                newly_sift: dict[int, Any] = {}
                matches, common = verify_hits(
                    panels, rows, hits, raw_blobs,
                    predecoded=predecoded, newly_decoded=newly_decoded,
                    presift=presift, newly_sift=newly_sift,
                )
                if newly_decoded or newly_sift:
                    with self._lock:
                        idx = self._panel_index()
                        if newly_decoded:
                            idx.put_decoded(newly_decoded)
                        if newly_sift:
                            idx.put_sift(newly_sift)
            else:
                matches, common = [], []
        else:
            matches, common = [], []

        with self._lock:
            with self._db:
                changed = self._panel_index().commit_replace(sha256, work, panels, matches, common)
                for other in changed:
                    self._refresh(other)

    def index_pictures(self, sha256: str, items: list, work: str) -> None:
        """Keep a document's pictures for the search for shared parts, which `refresh_shared_parts`
        runs once for all new ones."""
        with self._lock:
            with self._db:
                self._part_index().replace(sha256, work, items)

    def refresh_shared_parts(self) -> int:
        """Search the pictures added since the last time for parts they share with others, and bring
        the reports concerned up to date."""
        with self._lock:
            with self._db:
                changed = self._part_index().search()
                for sha256 in sorted(changed):
                    self._refresh(sha256)
        return len(changed)

    def _part_index(self):
        if self._parts is None:
            from .images.sharedparts import SharedParts

            self._panel_index()  # holds the table of matches
            self._parts = SharedParts(self._db)
        return self._parts

    def _with_shared_images(self, report: dict[str, Any], sha256: str) -> dict[str, Any]:
        from .check import regrade
        from .images import panelindex
        from .model import Finding

        index = self._panel_index()
        kept = [f for f in report["findings"] if f.get("detector") != panelindex.NAME]
        matches = index.matches_of(sha256)
        if len(kept) == len(report["findings"]) and not matches:
            return report
        others = sorted({m["other"] for m in matches})
        papers: dict[str, dict[str, Any]] = {}
        for i in range(0, len(others), 500):
            chunk = others[i : i + 500]
            placeholders = ",".join("?" * len(chunk))
            for row in self._db.execute(
                f"SELECT sha256, id, title, format FROM papers WHERE sha256 IN ({placeholders})", chunk
            ):
                papers[row["sha256"]] = {"id": row["id"], "title": row["title"], "format": row["format"]}
        findings = [Finding.from_dict(f) for f in kept]
        shared = panelindex.finding(matches, papers)
        if shared is not None:
            shared.tool = "cross-paper-images"
        return regrade(report, findings + ([shared] if shared else []))

    def _with_shared_text(self, report: dict[str, Any], sha256: str) -> dict[str, Any]:
        from . import textindex
        from .check import regrade
        from .model import Finding

        index = self._text_index()
        kept = [f for f in report["findings"] if f.get("detector") != textindex.NAME]
        matches = index.matches_of(sha256)
        if len(kept) == len(report["findings"]) and not matches:
            return report
        others = sorted({m["other"] for m in matches})
        papers: dict[str, dict[str, Any]] = {}
        for i in range(0, len(others), 500):
            chunk = others[i : i + 500]
            placeholders = ",".join("?" * len(chunk))
            for row in self._db.execute(
                f"SELECT sha256, id, title, format FROM papers WHERE sha256 IN ({placeholders})", chunk
            ):
                papers[row["sha256"]] = {"id": row["id"], "title": row["title"], "format": row["format"]}
        findings = [Finding.from_dict(f) for f in kept]
        shared = textindex.finding(matches, papers)
        if shared is not None:
            shared.tool = "cross-paper-text"
        return regrade(report, findings + ([shared] if shared else []))

    def _with_shared_values(self, report: dict[str, Any], sha256: str) -> dict[str, Any]:
        from . import valueindex
        from .check import regrade
        from .model import Finding

        index = self._value_index()
        kept = [f for f in report["findings"] if f.get("detector") != valueindex.NAME]
        if not index.known(sha256):  # values not read here: a report copied from another collection keeps what it says
            return report
        matches = index.matches_of(sha256)
        if len(kept) == len(report["findings"]) and not matches:
            return report
        others = sorted({m["other"] for m in matches})
        papers: dict[str, dict[str, Any]] = {}
        if others:
            for row in self._db.execute(
                f"SELECT sha256, id, title FROM papers WHERE sha256 IN ({','.join('?' * len(others))})", others
            ):
                papers[row["sha256"]] = {"id": row["id"], "title": row["title"]}
        shared = valueindex.finding(matches, papers)
        if shared is not None:
            shared.tool = "cross-paper-values"
        return regrade(report, [Finding.from_dict(f) for f in kept] + ([shared] if shared else []))

    def _with_provenance_cluster(self, report: dict[str, Any], sha256: str) -> dict[str, Any]:
        from . import provenanceindex
        from .check import regrade
        from .model import Finding

        index = self._provenance_index()
        kept = [f for f in report["findings"] if f.get("detector") != provenanceindex.NAME]
        cluster = index.cluster_of(sha256)
        if len(kept) == len(report["findings"]) and not cluster:
            return report
        others = cluster["others"] if cluster else []
        papers: dict[str, dict[str, Any]] = {}
        for i in range(0, len(others), 500):
            chunk = others[i : i + 500]
            placeholders = ",".join("?" * len(chunk))
            for row in self._db.execute(
                f"SELECT sha256, id, title, format FROM papers WHERE sha256 IN ({placeholders})", chunk
            ):
                papers[row["sha256"]] = {"id": row["id"], "title": row["title"], "format": row["format"]}
        findings = [Finding.from_dict(f) for f in kept]
        shared = provenanceindex.finding(cluster, papers)
        if shared is not None:
            shared.tool = "cross-paper-provenance"
        return regrade(report, findings + ([shared] if shared else []))

    def _refresh(self, sha256: str) -> None:
        """Rebuild cross-paper findings of a stored paper (caller holds the lock)."""
        row = self._db.execute("SELECT id, path, report FROM papers WHERE sha256 = ?", (sha256,)).fetchone()
        if row is None:
            return
        report = self._with_shared_images(json.loads(row["report"]), sha256)
        report = self._with_shared_text(report, sha256)
        report = self._with_shared_values(report, sha256)
        report = self._with_provenance_cluster(report, sha256)
        report = self._with_shared_background(report, sha256)
        report = self._with_approvals(report, sha256)
        fkeys, kinds, link, refs_checked, citation_count, journal_impact_2yr, tmeta, institutions = _summary_fields(report, row["path"])
        self._db.execute(
            "UPDATE papers SET priority = ?, report = ?, finding_keys = ?, kinds = ?, link = ?, refs_checked = ?, "
            "citation_count = ?, journal_impact_2yr = ?, triage_meta = ?, institutions = ? WHERE id = ?",
            (report["priority"], json.dumps(report, ensure_ascii=False), fkeys, kinds, link, refs_checked,
             citation_count, journal_impact_2yr, tmeta, institutions, row["id"]),
        )

    def _row_to_summary(self, row: sqlite3.Row, verdicts: dict[str, dict[str, Any]]) -> dict[str, Any]:
        if row["finding_keys"] is not None and row["kinds"] is not None:
            keys = json.loads(row["finding_keys"])
            kinds = json.loads(row["kinds"])
            link = row["link"]
            citation_count = row["citation_count"]
            journal_impact_2yr = row["journal_impact_2yr"]
            raw_tm = row["triage_meta"] if "triage_meta" in row.keys() else None
            tmeta = json.loads(raw_tm) if raw_tm else {}
            institutions = row["institutions"] if "institutions" in row.keys() else None
        else:
            report = json.loads(row["report"])
            keys = [finding_key(f) for f in report["findings"]]
            kinds = finding_kinds(report["findings"])
            link = paper_link(report, row["path"])
            citation_count, journal_impact_2yr = _report_metrics(report)
            tmeta = _triage_meta(report)
            institutions = _report_institutions(report)
        done = sum(1 for k in keys if k in verdicts)
        return {
            "id": row["id"],
            "path": row["path"],
            "title": row["title"],
            "format": row["format"],
            "priority": row["priority"],
            "findings": len(keys),
            "reviewed": done,
            "confirmed": sum(1 for k in keys if verdicts.get(k, {}).get("verdict") == "confirmed"),
            "status": "nothing to review" if not keys else ("reviewed" if done == len(keys) else ("in progress" if done else "to review")),
            "checked_at": row["checked_at"],
            "kinds": kinds,
            "link": link,
            "citation_count": citation_count,
            "journal_impact_2yr": journal_impact_2yr,
            "institutions": institutions,
            "needs_review": tmeta.get("needs_review", len(keys)),
            "allowed_only": bool(tmeta.get("allowed_only", False)),
            "opinion_priority": tmeta.get("opinion_priority"),
        }

    def papers(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, path, title, format, priority, checked_at, finding_keys, kinds, link, "
                "citation_count, journal_impact_2yr, triage_meta, institutions, "
                "CASE WHEN finding_keys IS NULL THEN report ELSE NULL END AS report FROM papers"
            ).fetchall()
            all_verdicts: dict[int, dict[str, dict[str, Any]]] = {}
            for r in self._db.execute("SELECT paper_id, finding_key, verdict FROM verdicts").fetchall():
                all_verdicts.setdefault(r["paper_id"], {})[r["finding_key"]] = {"verdict": r["verdict"]}
        out = [self._row_to_summary(row, all_verdicts.get(row["id"], {})) for row in rows]
        out.sort(key=lambda p: (-PRIORITY_RANK.get(p["priority"], 0), p["status"] == "reviewed", -p["findings"], p["id"]))
        return out

    def paper_summary(self, paper_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT id, path, title, format, priority, checked_at, finding_keys, kinds, link, "
                "citation_count, journal_impact_2yr, triage_meta, institutions, "
                "CASE WHEN finding_keys IS NULL THEN report ELSE NULL END AS report FROM papers WHERE id = ?",
                (paper_id,),
            ).fetchone()
            if row is None:
                return None
            verdicts = {
                r["finding_key"]: {"verdict": r["verdict"]}
                for r in self._db.execute("SELECT finding_key, verdict FROM verdicts WHERE paper_id = ?", (paper_id,)).fetchall()
            }
        return self._row_to_summary(row, verdicts)

    def paper(self, paper_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
            if row is None:
                return None
            verdicts = self.verdicts(paper_id)
        report = json.loads(row["report"])
        for f in report["findings"]:
            f["key"] = finding_key(f)
            f["verdict"] = verdicts.get(f["key"])
        cites = row["citation_count"]
        jif = row["journal_impact_2yr"]
        if cites is None and jif is None:
            cites, jif = _report_metrics(report)
        insts = row["institutions"] if "institutions" in row.keys() else None
        if not insts:
            insts = _report_institutions(report)
        return {
            "id": row["id"], "path": row["path"], "checked_at": row["checked_at"], "report": report,
            "link": paper_link(report, row["path"]),
            "citation_count": cites, "journal_impact_2yr": jif, "institutions": insts,
        }

    def set_metrics(
        self,
        paper_id: int,
        *,
        citation_count: int | None = None,
        journal_impact_2yr: float | None = None,
        journal_h_index: int | None = None,
        metrics_source: str | None = None,
        institutions: str | list[str] | None = None,
    ) -> None:
        """Persist paper citation count, 2-year journal impact metric, and institutions onto a paper row & report."""
        with self._lock:
            row = self._db.execute("SELECT report FROM papers WHERE id = ?", (paper_id,)).fetchone()
            if row is None:
                return
            report = json.loads(row["report"])
            work = dict(report.get("work") or {})
            if citation_count is not None:
                work["citation_count"] = int(citation_count)
            if journal_impact_2yr is not None:
                work["journal_impact_2yr"] = round(float(journal_impact_2yr), 3)
            if journal_h_index is not None:
                work["journal_h_index"] = int(journal_h_index)
            if metrics_source is not None:
                work["metrics_source"] = metrics_source
            if institutions is not None:
                work["institutions"] = institutions
            report["work"] = work
            cites, jif = _report_metrics(report)
            insts = _report_institutions(report)
            self._db.execute(
                "UPDATE papers SET report = ?, citation_count = ?, journal_impact_2yr = ?, institutions = ? WHERE id = ?",
                (json.dumps(report, ensure_ascii=False), cites, jif, insts, paper_id),
            )
            self._db.commit()

    def set_second_opinion(self, paper_id: int, opinion: dict[str, Any]) -> None:
        """Persist a `second_opinion` result onto a stored paper without modifying existing verdicts."""
        with self._lock:
            row = self._db.execute("SELECT report FROM papers WHERE id = ?", (paper_id,)).fetchone()
            if row is None:
                return
            report = json.loads(row["report"])
            report["second_opinion"] = opinion
            tmeta = json.dumps(_triage_meta(report), ensure_ascii=False)
            self._db.execute(
                "UPDATE papers SET report = ?, triage_meta = ? WHERE id = ?",
                (json.dumps(report, ensure_ascii=False), tmeta, paper_id),
            )
            self._db.commit()

    def path_of(self, paper_id: int) -> tuple[str, str] | None:
        with self._lock:
            row = self._db.execute("SELECT path, format FROM papers WHERE id = ?", (paper_id,)).fetchone()
        return (row["path"], row["format"]) if row else None

    # Verdicts -------------------------------------------------------------------------

    def verdicts(self, paper_id: int) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT finding_key, verdict, note, updated_at FROM verdicts WHERE paper_id = ?",
                                    (paper_id,)).fetchall()
        return {r["finding_key"]: {"verdict": r["verdict"], "note": r["note"], "updated_at": r["updated_at"]} for r in rows}

    def reviewed_findings(self) -> list[tuple[int, dict[str, Any], dict[str, Any]]]:
        """All (paper_id, finding, verdict_info) triples for findings that have a recorded verdict."""
        with self._lock:
            rows = self._db.execute(
                "SELECT DISTINCT p.id, p.report FROM papers p JOIN verdicts v ON v.paper_id = p.id"
            ).fetchall()
            vrows = self._db.execute(
                "SELECT paper_id, finding_key, verdict, note, updated_at FROM verdicts"
            ).fetchall()
        by_paper: dict[int, dict[str, dict[str, Any]]] = {}
        for r in vrows:
            by_paper.setdefault(r["paper_id"], {})[r["finding_key"]] = {
                "verdict": r["verdict"], "note": r["note"], "updated_at": r["updated_at"],
            }
        out: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
        for row in rows:
            pid = row["id"]
            vmap = by_paper.get(pid, {})
            if not vmap:
                continue
            report = json.loads(row["report"])
            for f in report.get("findings", []):
                k = finding_key(f)
                if k in vmap:
                    out.append((pid, f, vmap[k]))
        return out

    def set_verdict(self, paper_id: int, key: str, verdict: str | None, note: str = "") -> None:
        if verdict is not None and verdict not in VERDICTS:
            raise ValueError(f"unknown verdict: {verdict}")
        with self._lock:
            if verdict is None:
                self._db.execute("DELETE FROM verdicts WHERE paper_id = ? AND finding_key = ?", (paper_id, key))
            else:
                self._db.execute(
                    "INSERT INTO verdicts (paper_id, finding_key, verdict, note, updated_at) VALUES (?,?,?,?,?) "
                    "ON CONFLICT(paper_id, finding_key) DO UPDATE SET verdict=excluded.verdict, note=excluded.note, "
                    "updated_at=excluded.updated_at",
                    (paper_id, key, verdict, note[:5000], time.time()),
                )
            self._db.commit()
