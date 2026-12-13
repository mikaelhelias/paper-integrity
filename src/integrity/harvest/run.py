# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run harvest jobs: download each work's files, check them into the review store, and keep
the files only when the policy says so. Resumable: unfinished jobs are picked up next time."""
from __future__ import annotations

import multiprocessing
import os
import re
import shutil
import threading
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable

from ..check import _sha256, check_file, merge_reports
from ..images import embeddings
from ..parse import ParseError
from ..ruleset import load_rules
from ..tools import select
from .model import FILE_NAMES
from .net import Fetcher, FetchFailed

_ORIG_CHECK_FILE = check_file
_WORKER_RULES_CACHE: dict[tuple[tuple[str, ...], tuple[str, ...]], Any] = {}


def max_workers() -> int:
    """Upper bound on worker concurrency: honours INTEGRITY_MAX_WORKERS when set, else CPU count (at least 4)."""
    env = os.environ.get("INTEGRITY_MAX_WORKERS", "").strip()
    if env:
        try:
            v = int(env)
            if v >= 1:
                return v
        except ValueError:
            pass
    return max(4, os.cpu_count() or 4)


class _CaptureCollection:
    """In-worker stand-in for `Store` that captures cross-paper fingerprints without touching SQLite."""

    def __init__(self) -> None:
        self.panels: list[tuple[str, list[Any], str]] = []
        self.texts: list[tuple[str, list[Any], str]] = []
        self.provenance: list[tuple[str, Any, str]] = []
        self.backgrounds: list[tuple[str, list[Any], str]] = []
        self.approvals: list[tuple[str, Any, str]] = []
        self.pictures: list[tuple[str, list[Any], str]] = []
        self.values: list[tuple[str, Any, str]] = []

    def index_panels(self, sha256: str, panels_list: list[Any], work: str) -> None:
        self.panels.append((sha256, panels_list, work))

    def index_text(self, sha256: str, fps: list[Any], work: str) -> None:
        self.texts.append((sha256, fps, work))

    def index_provenance(self, sha256: str, rec: Any, work: str) -> None:
        self.provenance.append((sha256, rec, work))

    def index_backgrounds(self, sha256: str, items: list[Any], work: str) -> None:
        self.backgrounds.append((sha256, items, work))

    def index_approvals(self, sha256: str, paper: Any, work: str) -> None:
        self.approvals.append((sha256, paper, work))

    def index_pictures(self, sha256: str, items: list[Any], work: str) -> None:
        self.pictures.append((sha256, items, work))

    def index_values(self, sha256: str, paper: Any, work: str) -> None:
        self.values.append((sha256, paper, work))


def replay_captured(store, captured: tuple[list[Any], ...]) -> None:
    """Replay cross-paper panels, text fingerprints, provenance metadata, blot backgrounds, approval
    numbers, whole pictures and measured values into `store` on the main process."""
    panels_cap, texts_cap, prov_cap, backgrounds_cap, approvals_cap, pictures_cap = captured[:6]
    values_cap = captured[6] if len(captured) > 6 else []
    for sha, pnl_list, grp in panels_cap:
        store.index_panels(sha, pnl_list, grp)
    for sha, txt_list, grp in texts_cap:
        store.index_text(sha, txt_list, grp)
    for sha, prov_rec, grp in prov_cap:
        store.index_provenance(sha, prov_rec, grp)
    for sha, items, grp in backgrounds_cap:
        store.index_backgrounds(sha, items, grp)
    for sha, paper, grp in approvals_cap:
        store.index_approvals(sha, paper, grp)
    for sha, items, grp in pictures_cap:
        store.index_pictures(sha, items, grp)
    for sha, paper, grp in values_cap:
        store.index_values(sha, paper, grp)


def worker_check_with_capture(
    path_str: str,
    phrases: tuple[str, ...],
    allowlist: tuple[str, ...],
    group: str | None,
    tools: list[str] | None,
    skip: list[str] | None,
    sha256: str | None,
    pubpeer: bool,
    approvals: bool = False,
) -> tuple[dict[str, Any], tuple[list[Any], ...]]:
    """Run full single-paper screening + cross-paper fingerprint extraction inside a worker process."""
    key = (phrases, allowlist)
    rules = _WORKER_RULES_CACHE.get(key)
    if rules is None:
        rules = load_rules(phrases, allowlist)
        _WORKER_RULES_CACHE[key] = rules
    cap = _CaptureCollection()
    report = _ORIG_CHECK_FILE(
        path_str, rules, collection=cap, group=group, tools=tools, skip=skip,
        sha256=sha256, pubpeer=pubpeer, approvals=approvals,
    )
    return report, (cap.panels, cap.texts, cap.provenance, cap.backgrounds, cap.approvals, cap.pictures, cap.values)

KEEP = ("flagged", "all", "none")  # flagged: keep the files of works with any finding
_WIN_RESERVED = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
)


def _safe_segment(text: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^\w.\-]+", "_", str(text or "")).strip(". ")
    if not cleaned or cleaned in (".", "..") or cleaned.split(".", 1)[0].lower() in _WIN_RESERVED:
        return f"_{cleaned or fallback}"
    return cleaned


def _folder_name(ident: str) -> str:
    return _safe_segment(ident, "work")


def _safe_dest(folder: Path, source: str, ident: str) -> Path:
    root = folder.resolve()
    dest = (root / _safe_segment(source, "source") / _folder_name(ident)).resolve()
    if dest == root or not dest.is_relative_to(root):
        raise ValueError(f"refusing path outside harvest directory: {source!r}/{ident!r}")
    return dest


def _reference_file(reports: dict[Path, dict]) -> Path | None:
    """JATS XML (structured references), then LaTeX with a bibliography, then the PDF."""
    def rank(item):
        path, report = item
        fmt, total = report["file"]["format"], (report.get("references") or {}).get("total", 0)
        return (total > 0, {"jats": 3, "latex": 2, "pdf": 1}.get(fmt, 0))

    path, report = max(reports.items(), key=rank)
    return path if (report.get("references") or {}).get("total", 0) else None


def process_job(work: dict[str, Any], store, fetcher: Fetcher, rules, folder: Path, roles: set[str],
                keep: str = "flagged", client=None, index=None, tools: list[str] | None = None,
                skip: list[str] | None = None, pubpeer: bool = False,
                process_pool: ProcessPoolExecutor | None = None,
                phrases: tuple[str, ...] = (), allowlist: tuple[str, ...] = (),
                approvals: bool = False) -> tuple[str, str]:
    """Fetch, check and store one work; returns (status, note)."""
    dest = _safe_dest(folder, work["source"], work["ident"])
    group = work.get("group") or work["key"]
    paths: list[Path] = []
    notes: list[str] = []
    for role, url in work.get("files", {}).items():
        if role == "page":  # saved by the crawl, images included
            page = dest / FILE_NAMES[role]
            if page.is_file():
                paths.append(page)
            else:
                notes.append("page: no longer on disk, crawl the site again")
            continue
        if role == "fetchpdf":
            from .doi import fetch_with_fetchpdf

            try:
                paths.extend(fetch_with_fetchpdf(url, dest, roles))
            except FetchFailed as exc:
                notes.append(f"fetchpdf: {exc}")
            continue
        if role.startswith("supplement_"):
            if "supplement" not in roles:
                continue
            raw_name = role.split(":", 1)[1] if ":" in role else f"{role}.pdf"
            fname = _safe_segment(raw_name, "supplement.pdf")
        elif role not in roles:
            continue
        else:
            fname = FILE_NAMES.get(role) or _safe_segment(role, "file")
        path = (dest / fname).resolve()
        if not path.is_relative_to(dest):
            notes.append(f"{role}: disallowed filename")
            continue
        try:
            if not path.exists():
                fetcher.download(url, path)
            paths.append(path)
        except FetchFailed as exc:
            notes.append(f"{role}: {exc}")
    if not paths:
        return "failed", "; ".join(notes) or "no files to fetch"

    # Deduplicate identical files (e.g., PDF-only arXiv papers where /pdf and /e-print are identical)
    # so the second copy does not overwrite the first copy's reference results in SQLite.
    unique_paths: list[tuple[Path, str | None]] = []
    seen_shas: set[str] = set()
    for path in paths:
        sha = _sha256(path)
        if sha and sha in seen_shas:
            continue
        if sha:
            seen_shas.add(sha)
        unique_paths.append((path, sha))

    reports: dict[Path, dict] = {}
    use_proc = process_pool is not None and check_file is _ORIG_CHECK_FILE
    for idx_path, (path, sha) in enumerate(unique_paths):
        try:
            # Query PubPeer once per work (on the first file) to avoid duplicate lookups for PDF+XML pairs.
            if use_proc and process_pool is not None:
                fut = process_pool.submit(
                    worker_check_with_capture,
                    str(path), phrases, allowlist, group, tools, skip, sha, pubpeer and idx_path == 0,
                    approvals,
                )
                rep, captured = fut.result()
                replay_captured(store, captured)
                reports[path] = rep
            else:
                reports[path] = check_file(
                    path, rules, collection=store, group=group, tools=tools, skip=skip,
                    sha256=sha, pubpeer=pubpeer and idx_path == 0, approvals=approvals,
                )
        except (ParseError, OSError) as exc:
            notes.append(f"{path.name}: {exc}")
    wants_refs = "references" in [t.name for t in select(tools, skip)]
    if reports and wants_refs and (client is not None or index is not None):
        # Look references up once per work, in the file that lists them most reliably.
        best = _reference_file(reports)
        if best is not None:
            try:
                best_sha = reports[best]["file"].get("sha256")
                reports[best] = merge_reports(
                    reports[best],
                    check_file(best, rules, client, None, index, tools=["references"], sha256=best_sha),
                )
            except (ParseError, OSError) as exc:
                notes.append(f"references: {exc}")
    priorities = []
    extra_work_keys = (
        "cohort", "seed_doi", "seed_paper_title", "seed_author_id",
        "seed_author_name", "seed_author_orcid", "seed_author_roles", "seed_author_link",
        "citation_count", "journal_impact_2yr",
    )
    for report in reports.values():
        w_meta = {k: work.get(k) for k in ("key", "source", "ident", "doi", "licence", "landing", "title")}
        for ek in extra_work_keys:
            if work.get(ek) is not None:
                w_meta[ek] = work[ek]
        report["work"] = w_meta
        store.add_report(report)
        priorities.append(report["priority"])
    # A crawled page is kept whatever was found: vendors replace images without notice, and a
    # later page may turn out to share its blot background.
    crawled = "page" in work.get("files", {})
    if not priorities:
        if not crawled:
            shutil.rmtree(dest, ignore_errors=True)
        return "failed", "; ".join(notes) or "no file could be read"
    flagged = any(p != "none" for p in priorities)
    if keep == "none" or (keep == "flagged" and not flagged and not crawled):
        shutil.rmtree(dest, ignore_errors=True)
    best = max(priorities, key=["none", "low", "medium", "high"].index)
    return "done", f"priority {best}" + (f"; {'; '.join(notes)}" if notes else "")


def _screening_pool(workers: int) -> ProcessPoolExecutor:
    if embeddings._gpu_client is None:
        return ProcessPoolExecutor(max_workers=workers)
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=embeddings.attach_gpu, initargs=(embeddings._gpu_client,))


def run_jobs(store, fetcher: Fetcher, rules, folder: Path, roles: set[str], keep: str = "flagged",
             client=None, index=None, workers: int = 2, tools: list[str] | None = None, skip: list[str] | None = None,
             report: Callable[[int, int, dict, str, str], None] | None = None,
             stop: threading.Event | None = None, pubpeer: bool = False,
             phrases: tuple[str, ...] = (), allowlist: tuple[str, ...] = (),
             approvals: bool = False) -> dict[str, int]:
    """Process every pending job; `report(n, total, work, status, note)` after each one.

    When `workers > 1` and multiple jobs are queued, CPU-heavy PDF/image/detector screening runs
    across a `ProcessPoolExecutor` (avoiding GIL contention, ~4x faster than threads) while
    downloads, SQLite persistence, and cross-paper indexing stay coordinated in the main process.
    """
    jobs = store.pending_jobs()
    counts = {"done": 0, "failed": 0}
    if not jobs:
        return counts
    n_workers = max(1, min(workers, max_workers()))
    use_proc_pool = n_workers > 1 and len(jobs) > 1 and check_file is _ORIG_CHECK_FILE
    proc_pool = _screening_pool(n_workers) if use_proc_pool else None
    lock = threading.Lock()
    done = 0

    def one(work):
        nonlocal done
        if stop is not None and stop.is_set():
            return
        store.set_job(work["key"], "running")
        try:
            status, note = process_job(
                work, store, fetcher, rules, folder, roles, keep, client, index, tools, skip,
                pubpeer=pubpeer, process_pool=proc_pool, phrases=phrases, allowlist=allowlist,
                approvals=approvals,
            )
        except Exception as exc:  # one bad paper must not stop the batch
            status, note = "failed", f"{type(exc).__name__}: {exc}"
        store.set_job(work["key"], status, note)
        with lock:
            done += 1
            counts[status] = counts.get(status, 0) + 1
            if report:
                report(done, len(jobs), work, status, note)

    stop_evt = stop or threading.Event()
    interrupted = False
    try:
        with ThreadPoolExecutor(n_workers) as pool:
            pending = {pool.submit(one, w) for w in jobs}
            try:
                while pending:
                    finished, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                    for f in finished:
                        f.result()
            except KeyboardInterrupt:
                interrupted = True
                stop_evt.set()
                for f in pending:
                    f.cancel()
                raise
    finally:
        if proc_pool is not None:
            proc_pool.shutdown(wait=not interrupted, cancel_futures=interrupted)
        store.refresh_backgrounds()
        store.refresh_shared_parts()
        store.refresh_approvals()
    return counts
