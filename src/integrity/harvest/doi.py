# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional DOI/PMID harvester backed by `fetchpdf` (PDF, JATS XML, non-PMC SI/SM & data).

`fetchpdf` is an optional MIT-licensed package (`pip install fetchpdf` or `pip install -e .[fetch]`)
that resolves DOIs and PMIDs across Unpaywall, Europe PMC, Crossref, OpenAlex, Semantic Scholar,
CORE, OSF, Figshare, SSRN, and DataCite, and can retrieve publisher supplementary materials and
linked external dataset deposits.

Each identifier is downloaded into its own per-work folder so main PDFs, JATS XML, numbered SI
siblings (`<stem>_1.pdf`, `<stem>_2.xlsx`), and linked data artifacts are screened together under
the same work group without false cross-paper reuse matches.
"""
from __future__ import annotations

import csv
import importlib
import importlib.util
import inspect
import json
import re
from pathlib import Path
from typing import Any

from .model import Work
from .net import FetchFailed

_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.I)
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_PMID_URL = re.compile(r"^https?://pubmed\.ncbi\.nlm\.nih\.gov/(\d{4,10})/?$", re.I)
_PMID_PREFIX = re.compile(r"^(?:pmid[:\s]*)?(\d{4,10})$", re.I)

_MAIN_SUFFIXES = frozenset({".pdf", ".xml"})
_SUPP_SUFFIXES = frozenset({".pdf", ".docx", ".xlsx", ".csv", ".tsv", ".svg", ".xml"})
_SKIP_SUFFIXES = frozenset({".json", ".md", ".html", ".htm", ".part", ".tmp", ".log"})
_SKIP_NAME_RE = re.compile(r"(?:_linked_artifacts|_manifest|_provenance|_metadata)\.", re.I)
_NUMBERED_SIBLING_RE = re.compile(r"^.+_\d+$")


def is_available() -> bool:
    """Whether the optional `fetchpdf` package is importable in this environment."""
    return importlib.util.find_spec("fetchpdf") is not None


def normalize_identifier(raw: str) -> tuple[str, str] | None:
    """Normalize a raw DOI or PMID string into `('doi', doi)` or `('pmid', pmid)`, else `None`."""
    text = (raw or "").strip().strip(".,;<>\"'")
    if not text or text.startswith("#"):
        return None
    m_url = _PMID_URL.match(text)
    if m_url:
        return ("pmid", m_url.group(1))
    m_pmid = _PMID_PREFIX.match(text)
    if m_pmid:
        return ("pmid", m_pmid.group(1))
    cleaned = _DOI_PREFIX.sub("", text).strip().rstrip(".,;")
    if _DOI_RE.match(cleaned):
        return ("doi", cleaned)
    return None


def _identifiers_from_file(path: Path) -> list[str]:
    """Read raw DOI/PMID tokens from a .txt, .csv, .tsv, or .jsonl file."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        out: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                out.append(line)
                continue
            if isinstance(obj, dict):
                for key in ("doi", "DOI", "pmid", "PMID", "identifier", "id"):
                    val = obj.get(key)
                    if isinstance(val, (str, int)) and str(val).strip():
                        out.append(str(val).strip())
                        break
            elif isinstance(obj, str):
                out.append(obj)
        return out

    if suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        rows = list(csv.reader(text.splitlines(), delimiter=delim))
        if not rows:
            return []
        header = [c.strip().lower() for c in rows[0]]
        col_idx: int | None = None
        for want in ("doi", "pmid", "identifier", "id"):
            if want in header:
                col_idx = header.index(want)
                break
        start = 1 if col_idx is not None else 0
        idx = col_idx if col_idx is not None else 0
        out = []
        for row in rows[start:]:
            if idx < len(row) and row[idx].strip():
                out.append(row[idx].strip())
        return out

    # Plain text: one identifier per line (or comma/whitespace-separated)
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for tok in re.split(r"[\s,]+", stripped):
            if tok:
                out.append(tok)
    return out


def load_identifiers(
    inline: list[str] | None = None,
    from_file: str | Path | None = None,
    limit: int | None = None,
) -> list[tuple[str, str]]:
    """Collect and deduplicate normalized `(kind, ident)` pairs from CLI flags and/or a file."""
    raw_tokens: list[str] = []
    for item in inline or ():
        for tok in re.split(r"[\s,]+", item.strip()):
            if tok:
                raw_tokens.append(tok)
    if from_file is not None:
        p = Path(from_file)
        if not p.is_file():
            raise ValueError(f"identifier file not found: {p}")
        raw_tokens.extend(_identifiers_from_file(p))

    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for tok in raw_tokens:
        norm = normalize_identifier(tok)
        if norm is None:
            continue
        dedup_key = (norm[0], norm[1].lower())
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        out.append(norm)
        if limit is not None and len(out) >= limit:
            break
    return out


def works_from_identifiers(items: list[tuple[str, str]]) -> list[Work]:
    """Convert normalized `(kind, ident)` pairs into resumable `Work` jobs for `fetchpdf`."""
    works: list[Work] = []
    for kind, ident in items:
        if kind == "doi":
            key = f"doi:{ident}"
            doi_val: str | None = ident
            landing = f"https://doi.org/{ident}"
        else:
            key = f"pmid:{ident}"
            doi_val = None
            landing = f"https://pubmed.ncbi.nlm.nih.gov/{ident}/"
        works.append(
            Work(
                key=key,
                source="doi",
                ident=ident,
                title=ident,
                doi=doi_val,
                published=None,
                licence=None,
                landing=landing,
                files={"fetchpdf": ident},
            )
        )
    return works


def _is_jats_xml(path: Path) -> bool:
    try:
        head = path.read_bytes()[:4096]
    except OSError:
        return False
    return b"<article" in head or b"JATS" in head or b"<pmc-articleset" in head


def _collect_downloaded_files(
    dest: Path,
    roles: set[str],
    primary_hint: Path | None = None,
) -> list[Path]:
    """Collect screenable manuscript and SI/data files placed in `dest` by `fetchpdf`.

    Main manuscript files (PDF / JATS XML) are returned first, followed by supplementary
    PDFs/DOCX/spreadsheets and linked dataset files.
    """
    want_pdf = "pdf" in roles
    want_xml = "xml" in roles
    want_supp = "supplement" in roles or "data" in roles
    want_data = "data" in roles

    root = dest.resolve()
    main_files: list[Path] = []
    supp_files: list[Path] = []

    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        suffix = f.suffix.lower()
        if suffix in _SKIP_SUFFIXES or _SKIP_NAME_RE.search(f.name):
            continue
        rel = f.relative_to(root)
        in_subdir = len(rel.parts) > 1
        in_data_dir = any(part.lower().endswith("_data_artifacts") for part in rel.parts[:-1])
        is_numbered = bool(_NUMBERED_SIBLING_RE.match(f.stem)) and (
            primary_hint is None or f.resolve() != primary_hint.resolve()
        )
        is_supp = in_subdir or is_numbered or suffix not in _MAIN_SUFFIXES

        if in_data_dir and not want_data:
            continue
        if suffix == ".xml" and not _is_jats_xml(f):
            continue

        if not is_supp:
            if (suffix == ".pdf" and want_pdf) or (suffix == ".xml" and want_xml):
                main_files.append(f)
            elif primary_hint is not None and f.resolve() == primary_hint.resolve() and suffix in _SUPP_SUFFIXES:
                main_files.append(f)
        elif want_supp and suffix in _SUPP_SUFFIXES:
            supp_files.append(f)

    # Order main files: PDF first (images/vectors), then JATS XML, then supplements
    main_files.sort(key=lambda p: (0 if p.suffix.lower() == ".pdf" else 1, p.name.lower()))
    return main_files + supp_files


def fetch_with_fetchpdf(
    ident: str,
    dest: Path,
    roles: set[str],
    *,
    delay: float = 0.2,
    module: Any | None = None,
) -> list[Path]:
    """Download a DOI or PMID (and optional SI/SM/data) into `dest` using `fetchpdf`.

    Native publisher PDFs, native JATS XML, and raw SI/data spreadsheets are preserved;
    XML-to-PDF and Markdown conversions are explicitly disabled so vector plots and raster
    figures remain intact for `integrity` screening.
    """
    mod = module
    if mod is None:
        if not is_available():
            raise FetchFailed(
                "fetchpdf is not installed (install with: pip install fetchpdf  or  pip install -e .[fetch])"
            )
        mod = importlib.import_module("fetchpdf")

    dest.mkdir(parents=True, exist_ok=True)
    primary_hint: Path | None = None
    batch_fn = getattr(mod, "batch_fetch_pdfs", None)
    single_fn = getattr(mod, "fetch_pdf", None)

    if callable(batch_fn):
        candidate_kwargs: dict[str, Any] = {
            "output_dir": str(dest),
            "get_xml_or_html": "xml" in roles,
            "prioritize_xml": "xml" in roles and "pdf" not in roles,
            "pull_supplementary": "supplement" in roles,
            "download_data_artifacts": "data" in roles,
            "to_markdown": False,
            "generate_pdf_from_xml": False,
            "generate_html_from_xml": False,
            "workers": 1,
            "delay": delay,
            "verbose": False,
            "track_source": True,
        }
        try:
            sig = inspect.signature(batch_fn)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            kwargs = candidate_kwargs if has_var_kw else {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
        except (TypeError, ValueError):
            kwargs = {"output_dir": str(dest)}

        try:
            results = batch_fn([ident], **kwargs)
        except Exception as exc:
            raise FetchFailed(f"fetchpdf error: {exc}") from exc

        if isinstance(results, (list, tuple)) and results:
            first = results[0]
            if isinstance(first, (list, tuple)) and len(first) >= 3 and first[1] and first[2]:
                cand = Path(str(first[2]))
                if cand.is_file():
                    primary_hint = cand
    elif callable(single_fn):
        target = dest / "paper.pdf"
        try:
            saved = single_fn(ident, str(target))
        except Exception as exc:
            raise FetchFailed(f"fetchpdf error: {exc}") from exc
        if saved:
            cand = Path(str(saved))
            if cand.is_file():
                primary_hint = cand
    else:
        raise FetchFailed("installed fetchpdf module exposes neither batch_fetch_pdfs nor fetch_pdf")

    collected = _collect_downloaded_files(dest, roles, primary_hint=primary_hint)
    if not collected and primary_hint is not None and primary_hint.is_file():
        if primary_hint.suffix.lower() not in _SKIP_SUFFIXES:
            collected = [primary_hint]
    if not collected:
        raise FetchFailed(f"fetchpdf did not retrieve any screenable files for {ident}")
    return collected
