# SPDX-License-Identifier: AGPL-3.0-or-later
"""Turn a paper file into a `Document`, choosing the parser from the file's content."""
from __future__ import annotations

import tarfile
import zipfile
from pathlib import Path

from ..model import Document
from ..textutil import LLM_TOPIC, normalize
from .webpage import is_image, is_page


class ParseError(Exception):
    """The file could not be read as a paper."""


def load_document(path: str | Path, *, need_images: bool = True, need_spans: bool = True,
                  need_vectors: bool = True) -> Document:
    path = Path(path)
    if not path.exists():
        raise ParseError(f"no such file or folder: {path}")
    kind = detect_format(path)
    if kind == "pdf":
        from .pdf import parse_pdf

        doc = parse_pdf(path, need_images=need_images, need_spans=need_spans, need_vectors=need_vectors)
    elif kind == "latex":
        from .latex import parse_latex

        doc = parse_latex(path, need_images=need_images, need_vectors=need_vectors)
    elif kind == "jats":
        from .jats import parse_jats

        try:
            doc = parse_jats(path)
        except Exception as exc:  # malformed XML
            raise ParseError(f"cannot read the XML: {exc}") from exc
    elif kind == "docx":
        from .docx import parse_docx

        doc = parse_docx(path, need_images=need_images, need_spans=need_spans)
    elif kind == "webpage":
        from .webpage import parse_page

        try:
            doc = parse_page(path, need_images=need_images)
        except ValueError as exc:
            raise ParseError(f"cannot read the saved page: {exc}") from exc
    elif kind == "image":
        from .webpage import parse_image

        doc = parse_image(path, need_images=need_images)
    elif kind == "spreadsheet":
        from .spreadsheet import parse_spreadsheet

        doc = parse_spreadsheet(path)
    else:
        from .plaintext import parse_text

        doc = parse_text(path)
    finish(doc)
    return doc


def detect_format(path: Path) -> str:
    if path.is_dir():
        return "latex"
    with path.open("rb") as fh:
        head = fh.read(4096)
    stripped = head.lstrip()
    if is_page(path, head):
        return "webpage"
    if is_image(head):
        return "image"
    if head.startswith(b"%PDF-") or (not stripped.startswith((b"\\", b"<?xml", b"<!")) and b"%PDF-" in head[:1024]):
        return "pdf"
    if b"<article" in head and (b"JATS" in head or b"jats" in head or b"<?xml" in head or path.suffix.lower() == ".xml"):
        return "jats"
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08") and _is_docx(path):
        return "docx"
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08") and _is_xlsx(path):
        return "spreadsheet"
    if path.suffix.lower() in {".csv", ".tsv"}:
        return "spreadsheet"
    if head[:2] == b"\x1f\x8b" or _is_tar(path):
        return "latex"  # arXiv source: .tar.gz, or a single gzipped .tex
    if path.suffix.lower() in {".tex", ".bbl", ".ltx"} or b"\\documentclass" in head or b"\\begin{" in head:
        return "latex"
    return "text"


def _is_tar(path: Path) -> bool:
    try:
        return tarfile.is_tarfile(path)
    except OSError:
        return False


def _is_docx(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return "word/document.xml" in zf.namelist()
    except (OSError, zipfile.BadZipFile):
        return False


def _is_xlsx(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return "xl/workbook.xml" in zf.namelist()
    except (OSError, zipfile.BadZipFile):
        return False


def finish(doc: Document) -> None:
    """Fill fields that depend on the whole document."""
    probe = " ".join(filter(None, [doc.title, doc.abstract]))
    if not doc.abstract:
        # Opening text only: AI-use declarations near the end must not mark the paper as LLM-themed.
        probe += " " + " ".join(b.text for b in doc.blocks[:5] if (b.page or 1) == 1)
    doc.llm_topic = bool(LLM_TOPIC.search(normalize(probe)))


__all__ = ["ParseError", "load_document", "detect_format"]
