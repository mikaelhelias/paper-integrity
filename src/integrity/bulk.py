# SPDX-License-Identifier: AGPL-3.0-or-later
"""Multi-core, sharded, hits-only bulk scanner designed for 100k–1M+ open-access papers.

Supports three presets (or any custom `--tools` / `--skip` list):
- `prng` (default): ultra-fast lazy-text vector-only PDF pass + XML/XLSX/CSV PRNG detection (~13/s/core)
- `fast`: all fast non-image, non-pixel-render tools (`prng-data`, `statistics`, `tortured-phrases`,
  `chatbot-text`, `ai-text`, `cell-lines`, `reagents`, `provenance`, `ai-disclosure`)
- `full`: every single-paper local tool (including `hidden-text`, `prompt-injection`, `ai-images`,
  `edited-backgrounds`, and `image-duplication`)

Input sources:
- Local files and directories (`.pdf`, `.xml`, `.xlsx`, `.csv`, `.tsv`, `.docx`, `.svg`, `.tar.gz`/`.tgz`)
- Bulk corpus tarballs (streamed in memory, never extracted to disk)
- Line/CSV/JSONL manifests of local paths, `PMC...` IDs, `s3://bucket/key` URIs, or `https://` URLs
- Deterministic `--shard K/N` partitioning across machines/Spot instances
- Append-only checkpoint resume (`--resume`) and optional direct import into `review.sqlite`
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from . import __version__
from .check import build_report, check_document
from .detectors import prng
from .model import Document, Finding, Strength
from .parse import ParseError, load_document
from .parse.vectors import extract_svg_bytes_vectors
from .ruleset import PhraseList, Rules, load_rules
from .tools import IMAGE_TOOLS, SPAN_TOOLS, VECTOR_TOOLS, select

BULK_SUFFIXES = frozenset({".pdf", ".xml", ".xlsx", ".csv", ".tsv", ".docx", ".svg", ".gz", ".tgz", ".tar"})
MEMBER_SUFFIXES = (".pdf", ".xml", ".xlsx", ".csv", ".tsv", ".docx", ".svg")
MAX_DOWNLOAD_BYTES = 60 * 1024 * 1024
MAX_TAR_MEMBER_BYTES = 50 * 1024 * 1024
MAX_TAR_MEMBERS = 50_000
_PMCID_RE = re.compile(r"^(PMC\d{4,})(?:\.(\d+))?$", re.I)
_S3_RE = re.compile(r"^s3://([^/]+)/(.+)$", re.I)
_EMPTY_RULES = Rules(PhraseList(), [], [])

PRESETS: dict[str, tuple[str, ...]] = {
    "prng": ("prng-data",),
    "fast": (
        "prng-data",
        "statistics",
        "tortured-phrases",
        "chatbot-text",
        "ai-text",
        "cell-lines",
        "reagents",
        "provenance",
        "ai-disclosure",
    ),
    "full": tuple(t.name for t in select() if "collection" not in t.needs and "reference lookups" not in t.needs),
}

# Per-worker cached rules so workers never reload rule JSON/TSV files on every paper
_WORKER_RULES: Rules | None = None


def resolve_bulk_tools(
    preset: str = "prng",
    tools: list[str] | None = None,
    skip: list[str] | None = None,
) -> tuple[str, ...]:
    """Resolve preset + optional `--tools` / `--skip` into a validated tuple of tool names."""
    if tools:
        chosen = select(tools, skip)
    else:
        if preset not in PRESETS:
            raise ValueError(f"unknown preset: {preset!r} (expected one of: {', '.join(PRESETS)})")
        chosen = select(list(PRESETS[preset]), skip)
    return tuple(t.name for t in chosen)


@dataclass(frozen=True)
class BulkConfig:
    tools: tuple[str, ...] = ("prng-data",)
    include_pdf_tables: bool = False
    include_supplements: bool = False
    min_strength: str = "weak"  # info | weak | moderate | strong
    phrases: tuple[str, ...] = ()
    allowlist: tuple[str, ...] = ()
    timeout: float = 30.0
    user_agent: str = f"integrity-bulk/{__version__}"

    @property
    def prng_only(self) -> bool:
        return self.tools == ("prng-data",)

    @property
    def need_images(self) -> bool:
        return any(t in IMAGE_TOOLS for t in self.tools)

    @property
    def need_spans(self) -> bool:
        return any(t in SPAN_TOOLS for t in self.tools)

    @property
    def need_vectors(self) -> bool:
        return any(t in VECTOR_TOOLS for t in self.tools)


@dataclass
class BulkSummary:
    total_items: int = 0
    scanned: int = 0
    skipped_resume: int = 0
    hits: int = 0
    errors: int = 0
    elapsed_seconds: float = 0.0

    @property
    def papers_per_sec(self) -> float:
        return self.scanned / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "scanned": self.scanned,
            "skipped_resume": self.skipped_resume,
            "hits": self.hits,
            "errors": self.errors,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "papers_per_sec": round(self.papers_per_sec, 2),
        }


def parse_shard(spec: str) -> tuple[int, int]:
    """Parse `'K/N'` (1-based) into `(k, n)`."""
    parts = spec.strip().split("/")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"invalid shard specification {spec!r}; expected K/N (e.g. 1/16)")
    k, n = int(parts[0]), int(parts[1])
    if n < 1 or not (1 <= k <= n):
        raise ValueError(f"invalid shard {k}/{n}: must satisfy 1 <= K <= N")
    return k, n


def in_shard(key: str, shard: tuple[int, int] | None) -> bool:
    if shard is None:
        return True
    k, n = shard
    return (zlib.crc32(key.encode("utf-8")) % n) == (k - 1)


def s3_to_https(uri: str) -> str:
    """Convert `s3://bucket/key` to standard public virtual-hosted HTTPS URL."""
    m = _S3_RE.match(uri.strip())
    if not m:
        return uri
    bucket, key = m.group(1), m.group(2).lstrip("/")
    return f"https://{bucket}.s3.amazonaws.com/{key}"


def _fetch_bytes(url: str, timeout: float, user_agent: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(MAX_DOWNLOAD_BYTES + 1)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"response exceeds {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB")
    return data


def _worker_rules(cfg: BulkConfig) -> Rules:
    global _WORKER_RULES
    if cfg.prng_only:
        return _EMPTY_RULES
    if _WORKER_RULES is None:
        _WORKER_RULES = load_rules(list(cfg.phrases) or None, list(cfg.allowlist) or None)
    return _WORKER_RULES


def _build_hit_report(doc: Document, findings: list[Finding], sha256: str | None, elapsed: float) -> dict[str, Any]:
    for f in findings:
        f.tool = prng.NAME
    report = build_report(doc, findings, _EMPTY_RULES)
    report["file"]["sha256"] = sha256
    report["tools"] = {
        prng.NAME: {
            "version": "3",
            "status": "ok",
            "findings": len(findings),
            "seconds": round(elapsed, 3),
        }
    }
    report["references"] = None
    return report


def _filter_findings(findings: list[Finding], min_strength: str) -> list[Finding]:
    min_rank = Strength(min_strength).rank
    return [f for f in findings if f.strength.rank >= min_rank]


def _report_passes_min_strength(report: dict[str, Any], min_strength: str) -> bool:
    min_rank = Strength(min_strength).rank
    for f in report.get("findings") or []:
        if f.get("category") == "ai_disclosure":
            continue
        try:
            if Strength(f["strength"]).rank >= min_rank:
                return True
        except ValueError:
            continue
    return False


def _run_tools_on_doc(doc: Document, sha256: str | None, cfg: BulkConfig) -> dict[str, Any] | None:
    rules = _worker_rules(cfg)
    report = check_document(doc, rules, tools=list(cfg.tools), sha256=sha256)
    report["file"]["sha256"] = sha256
    if not _report_passes_min_strength(report, cfg.min_strength):
        return None
    return report


def scan_bytes_bulk(
    label: str,
    data: bytes,
    cfg: BulkConfig,
) -> dict[str, Any] | None:
    """Scan one file's in-memory bytes using `cfg.tools`; returns a report dict only on hits."""
    started = time.perf_counter()
    low = label.lower()
    head = data[:1024]

    # Fast lazy-text PDF path when running PRNG-only
    if cfg.prng_only and (low.endswith(".pdf") or head.startswith(b"%PDF-")):
        doc, findings = prng.scan_pdf_prng_fast(
            data, path_label=label, include_tables=cfg.include_pdf_tables
        )
        if doc is None or not findings:
            return None
        kept = _filter_findings(findings, cfg.min_strength)
        if not kept:
            return None
        sha = hashlib.sha256(data).hexdigest()
        return _build_hit_report(doc, kept, sha, time.perf_counter() - started)

    # Standalone SVG vector figure
    if low.endswith(".svg"):
        if not cfg.need_vectors:
            return None
        series = extract_svg_bytes_vectors(data, label)
        if not series:
            return None
        doc = Document(path=label, format="text", title=Path(label).name, series=series)
        kept = _filter_findings(prng.detect(doc, _EMPTY_RULES), cfg.min_strength)
        if not kept:
            return None
        return _build_hit_report(doc, kept, hashlib.sha256(data).hexdigest(), time.perf_counter() - started)

    # General formats (PDF in fast/full mode, JATS XML, XLSX, CSV, TSV, DOCX)
    suffix = Path(label.split("::", 1)[-1]).suffix.lower() or ".bin"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(data)
        tmp_path = Path(tf.name)
    try:
        doc = load_document(
            tmp_path,
            need_images=cfg.need_images,
            need_spans=cfg.need_spans,
            need_vectors=cfg.need_vectors,
        )
        doc.path = label
        sha = hashlib.sha256(data).hexdigest()
        if cfg.prng_only:
            kept = _filter_findings(prng.detect(doc, _EMPTY_RULES), cfg.min_strength)
            if not kept:
                return None
            return _build_hit_report(doc, kept, sha, time.perf_counter() - started)
        return _run_tools_on_doc(doc, sha, cfg)
    except (ParseError, OSError):
        return None
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


def scan_bytes_prng(
    label: str,
    data: bytes,
    *,
    include_pdf_tables: bool = False,
    min_strength: str = "weak",
) -> dict[str, Any] | None:
    """Backwards-compatible PRNG-only wrapper around `scan_bytes_bulk`."""
    return scan_bytes_bulk(
        label,
        data,
        BulkConfig(tools=("prng-data",), include_pdf_tables=include_pdf_tables, min_strength=min_strength),
    )


def _is_latex_tar(path: Path) -> bool:
    """True if a tar archive appears to be a single LaTeX source bundle (contains .tex/.bbl)."""
    try:
        with tarfile.open(path, mode="r:*") as tar:
            for idx, m in enumerate(tar):
                if idx >= 40:
                    break
                if m.isfile() and m.name.lower().endswith((".tex", ".bbl", ".ltx")):
                    return True
    except (tarfile.TarError, OSError):
        return False
    return False


def scan_local_file(path: Path, cfg: BulkConfig) -> tuple[int, list[dict[str, Any]], list[str]]:
    """Scan one local file (or corpus tarball). Returns `(files_scanned, hit_reports, errors)`."""
    low = path.name.lower()
    if low.endswith((".tar.gz", ".tgz", ".tar")):
        if _is_latex_tar(path):
            started = time.perf_counter()
            try:
                doc = load_document(
                    path,
                    need_images=cfg.need_images,
                    need_spans=cfg.need_spans,
                    need_vectors=cfg.need_vectors,
                )
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                if cfg.prng_only:
                    kept = _filter_findings(prng.detect(doc, _EMPTY_RULES), cfg.min_strength)
                    if not kept:
                        return 1, [], []
                    return 1, [_build_hit_report(doc, kept, sha, time.perf_counter() - started)], []
                rep = _run_tools_on_doc(doc, sha, cfg)
                return 1, ([rep] if rep is not None else []), []
            except Exception as exc:
                return 0, [], [f"{path}: {exc}"]

        # Corpus tarball (e.g. PMC OA bulk archive): stream members in memory
        scanned = 0
        hits: list[dict[str, Any]] = []
        errs: list[str] = []
        try:
            with tarfile.open(path, mode="r:*") as tar:
                for idx, member in enumerate(tar):
                    if idx >= MAX_TAR_MEMBERS:
                        break
                    if not member.isfile() or member.size <= 0 or member.size > MAX_TAR_MEMBER_BYTES:
                        continue
                    if not member.name.lower().endswith(MEMBER_SUFFIXES):
                        continue
                    fh = tar.extractfile(member)
                    if fh is None:
                        continue
                    raw = fh.read(MAX_TAR_MEMBER_BYTES + 1)
                    if len(raw) > MAX_TAR_MEMBER_BYTES:
                        continue
                    scanned += 1
                    rep = scan_bytes_bulk(f"{path}::{member.name}", raw, cfg)
                    if rep is not None:
                        hits.append(rep)
        except Exception as exc:
            errs.append(f"{path}: {exc}")
        return scanned, hits, errs

    if cfg.prng_only and low.endswith(".pdf"):
        started = time.perf_counter()
        try:
            pdf_doc, findings = prng.scan_pdf_prng_fast(path, include_tables=cfg.include_pdf_tables)
            if pdf_doc is None or not findings:
                return 1, [], []
            kept = _filter_findings(findings, cfg.min_strength)
            if not kept:
                return 1, [], []
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            return 1, [_build_hit_report(pdf_doc, kept, sha, time.perf_counter() - started)], []
        except Exception as exc:
            return 0, [], [f"{path}: {exc}"]

    if low.endswith(".svg"):
        try:
            rep = scan_bytes_bulk(str(path), path.read_bytes(), cfg)
            return 1, ([rep] if rep is not None else []), []
        except Exception as exc:
            return 0, [], [f"{path}: {exc}"]

    started = time.perf_counter()
    try:
        doc = load_document(
            path,
            need_images=cfg.need_images,
            need_spans=cfg.need_spans,
            need_vectors=cfg.need_vectors,
        )
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if cfg.prng_only:
            kept = _filter_findings(prng.detect(doc, _EMPTY_RULES), cfg.min_strength)
            if not kept:
                return 1, [], []
            return 1, [_build_hit_report(doc, kept, sha, time.perf_counter() - started)], []
        rep = _run_tools_on_doc(doc, sha, cfg)
        return 1, ([rep] if rep is not None else []), []
    except Exception as exc:
        return 0, [], [f"{path}: {exc}"]


def scan_remote_item(item: str, cfg: BulkConfig) -> tuple[int, list[dict[str, Any]], list[str]]:
    """Stream a PMCID, `s3://` URI, or `https://` URL in memory and run selected tools."""
    m_pmc = _PMCID_RE.match(item.strip())
    if m_pmc:
        from .harvest import pmc
        from .harvest.net import Fetcher

        pmcid = m_pmc.group(1).upper()
        fetcher = Fetcher(timeout=cfg.timeout)
        work = pmc.article(fetcher, pmcid, include_supplements=cfg.include_supplements)
        if work is None:
            return 0, [], [f"{pmcid}: not found in PMC OA S3 bucket"]
        scanned = 0
        hits: list[dict[str, Any]] = []
        errs: list[str] = []
        for role, url in work.files.items():
            try:
                raw = _fetch_bytes(url, cfg.timeout, cfg.user_agent)
            except Exception as exc:
                errs.append(f"{pmcid} ({role}): {exc}")
                continue
            scanned += 1
            label = f"{work.ident}/{role.split(':', 1)[-1]}" if ":" in role else f"{work.ident}.{role}"
            rep = scan_bytes_bulk(label, raw, cfg)
            if rep is not None:
                rep["work"] = {
                    "key": work.key,
                    "source": work.source,
                    "ident": work.ident,
                    "doi": work.doi,
                    "licence": work.licence,
                    "landing": work.landing,
                    "title": work.title,
                }
                hits.append(rep)
        return scanned, hits, errs

    url = s3_to_https(item)
    try:
        raw = _fetch_bytes(url, cfg.timeout, cfg.user_agent)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return 0, [], [f"{item}: {exc}"]
    rep = scan_bytes_bulk(item, raw, cfg)
    return 1, ([rep] if rep is not None else []), []


# --- Worker Pool Entrypoints ----------------------------------------------------------------

def _init_worker(cfg: BulkConfig, multi_process: bool) -> None:
    """Warm up rules, float32 PRNG bank, and prevent ONNX thread oversubscription per worker."""
    if multi_process:
        os.environ.setdefault("INTEGRITY_ONNX_THREADS", "1")
    if cfg.need_vectors:
        prng._get_bank()
    if not cfg.prng_only:
        _worker_rules(cfg)


def _worker_scan(args: tuple[str, BulkConfig]) -> tuple[str, int, list[dict[str, Any]], list[str]]:
    item, cfg = args
    low = item.lower()
    if low.startswith(("http://", "https://", "s3://")) or _PMCID_RE.match(item):
        n, hits, errs = scan_remote_item(item, cfg)
        return item, n, hits, errs
    n, hits, errs = scan_local_file(Path(item), cfg)
    return item, n, hits, errs


# --- Manifest & Target Discovery ------------------------------------------------------------

def load_manifest(path: Path) -> list[str]:
    """Read items from a `.txt`, `.csv`, `.tsv`, or `.jsonl` manifest file."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    suffix = path.suffix.lower()
    items: list[str] = []

    if suffix == ".jsonl":
        for line in raw.splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, str):
                items.append(obj)
            elif isinstance(obj, dict):
                val = (
                    obj.get("path")
                    or obj.get("url")
                    or obj.get("s3_url")
                    or obj.get("pdf_url")
                    or obj.get("pmcid")
                    or obj.get("id")
                )
                if val:
                    items.append(str(val).strip())
        return items

    if suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        reader = csv.DictReader(io.StringIO(raw), delimiter=delim)
        cols = [c for c in (reader.fieldnames or []) if c]
        preferred = ("path", "file", "pdf_url", "s3_url", "url", "pmcid", "accession", "id")
        col = next((p for p in preferred for c in cols if c.strip().lower() == p), cols[0] if cols else None)
        if col is not None:
            actual_col = next(c for c in cols if c.strip().lower() == col.lower())
            for row in reader:
                val = (row.get(actual_col) or "").strip()
                if val:
                    items.append(val)
            return items

    for line in raw.splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            items.append(s)
    return items


def collect_items(targets: Iterable[str], manifest: Path | None = None) -> list[str]:
    """Expand local files, folders, and optional manifest into a deduplicated list of scan items."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        if item not in seen:
            seen.add(item)
            out.append(item)

    if manifest is not None:
        for item in load_manifest(manifest):
            _add(item)

    for raw in targets:
        if raw.lower().startswith(("http://", "https://", "s3://")) or _PMCID_RE.match(raw):
            _add(raw)
            continue
        p = Path(raw)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in BULK_SUFFIXES:
                    _add(str(f))
        elif p.is_file():
            _add(str(p))
    return out


# --- Main Orchestrator ----------------------------------------------------------------------

def _max_workers_cap() -> int | None:
    """Optional machine-local ceiling from `INTEGRITY_MAX_WORKERS` (unset = uncapped)."""
    raw = os.environ.get("INTEGRITY_MAX_WORKERS", "").strip()
    if raw.isdigit() and int(raw) >= 1:
        return int(raw)
    return None


def effective_workers(requested: int | None, pending_count: int) -> int:
    """Resolve worker count, applying optional `INTEGRITY_MAX_WORKERS` cap and pending item count."""
    n = max(1, requested if requested is not None else (os.cpu_count() or 1))
    cap = _max_workers_cap()
    if cap is not None:
        n = min(n, cap)
    return min(n, max(1, pending_count))


def run_bulk_scan(
    items: list[str],
    out_jsonl: Path,
    *,
    workers: int | None = None,
    shard: tuple[int, int] | None = None,
    resume: bool = False,
    checkpoint: Path | None = None,
    import_db: Path | None = None,
    config: BulkConfig | None = None,
    progress: Callable[[BulkSummary], None] | None = None,
) -> BulkSummary:
    """Run sharded multi-core screening across `items`, streaming hits-only JSONL."""
    cfg = config or BulkConfig()
    sharded = [it for it in items if in_shard(it, shard)]
    summary = BulkSummary(total_items=len(sharded))

    ckpt_path = checkpoint or (Path(f"{out_jsonl}.done") if resume else None)
    done_keys: set[str] = set()
    if resume and ckpt_path is not None and ckpt_path.exists():
        done_keys = {line.strip() for line in ckpt_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()}

    pending = [it for it in sharded if it not in done_keys]
    summary.skipped_resume = len(sharded) - len(pending)
    if not pending:
        return summary

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    store = None
    if import_db is not None:
        from .store import Store

        store = Store(import_db)

    n_workers = effective_workers(workers, len(pending))
    started = time.perf_counter()

    def _record(item_key: str, n_scanned: int, hit_reports: list[dict[str, Any]], errs: list[str], out_fh, ckpt_fh) -> None:
        summary.scanned += n_scanned
        summary.errors += len(errs)
        for rep in hit_reports:
            summary.hits += 1
            out_fh.write(json.dumps(rep, ensure_ascii=False) + "\n")
            if store is not None:
                store.add_report(rep)
        if hit_reports:
            out_fh.flush()
        if ckpt_fh is not None:
            ckpt_fh.write(item_key + "\n")
            ckpt_fh.flush()
        summary.elapsed_seconds = time.perf_counter() - started
        if progress is not None:
            progress(summary)

    mode = "a" if resume else "w"
    try:
        with out_jsonl.open(mode, encoding="utf-8") as out_fh:
            ckpt_fh = ckpt_path.open("a", encoding="utf-8") if ckpt_path is not None else None
            try:
                if n_workers == 1:
                    _init_worker(cfg, False)
                    for item in pending:
                        item_key, n_scanned, hit_reports, errs = _worker_scan((item, cfg))
                        _record(item_key, n_scanned, hit_reports, errs, out_fh, ckpt_fh)
                else:
                    max_in_flight = n_workers * 8
                    pending_iter = iter(pending)
                    in_flight: set[Future[tuple[str, int, list[dict[str, Any]], list[str]]]] = set()
                    with ProcessPoolExecutor(
                        max_workers=n_workers, initializer=_init_worker, initargs=(cfg, True)
                    ) as pool:
                        for _ in range(max_in_flight):
                            nxt = next(pending_iter, None)
                            if nxt is None:
                                break
                            in_flight.add(pool.submit(_worker_scan, (nxt, cfg)))
                        while in_flight:
                            done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                            for fut in done_futs:
                                item_key, n_scanned, hit_reports, errs = fut.result()
                                _record(item_key, n_scanned, hit_reports, errs, out_fh, ckpt_fh)
                                nxt = next(pending_iter, None)
                                if nxt is not None:
                                    in_flight.add(pool.submit(_worker_scan, (nxt, cfg)))
            finally:
                if ckpt_fh is not None:
                    ckpt_fh.close()
    finally:
        if store is not None:
            store.close()

    summary.elapsed_seconds = time.perf_counter() - started
    return summary
