# SPDX-License-Identifier: AGPL-3.0-or-later
"""Word manuscript (.docx / OOXML) parser using only the Python standard library.

Extracts body paragraphs, headings, abstract, references, tables, hidden text
(vanish/webHidden runs, white text, micro-font text, tracked deletions, comments,
headers/footers, document metadata), and embedded images from `word/media/`.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from ..model import Block, Document, TextSpan

MAX_ARCHIVE_BYTES = 150 * 1024 * 1024
MAX_XML_BYTES = 30 * 1024 * 1024
MAX_ZIP_MEMBERS = 2000
MAX_MEDIA_BYTES = 80 * 1024 * 1024
_ENTITY_DECL = re.compile(rb"<!\s*ENTITY\b", re.I)
_WS = re.compile(r"\s+")
_HEX_RGB = re.compile(r"^[0-9a-fA-F]{6}$")
_REF_HEADING = re.compile(r"^(?:references|bibliography|works\s+cited|literature\s+cited)\s*:?$", re.I)
_ABSTRACT_HEADING = re.compile(r"^abstract\s*:?$", re.I)
_APPENDIX_HEADING = re.compile(r"^(?:appendix|appendices|supplementary(?:\s+(?:material|information|data))?)\b", re.I)
_BODY_HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:introduction|background|methods?|materials?\s+and\s+methods?|"
    r"results?|discussion|conclusions?|acknowledgements?|funding|keywords?)\s*:?$",
    re.I,
)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _attr(el: ET.Element, name: str) -> str | None:
    for k, v in el.attrib.items():
        if _local(k) == name:
            return v
    return None


def _child(el: ET.Element, name: str) -> ET.Element | None:
    for c in el:
        if _local(c.tag) == name:
            return c
    return None


def _read_xml(zf: zipfile.ZipFile, name: str) -> ET.Element | None:
    try:
        info = zf.getinfo(name)
    except KeyError:
        return None
    if info.file_size > MAX_XML_BYTES:
        raise ValueError(f"{name} larger than {MAX_XML_BYTES // (1024 * 1024)} MB")
    with zf.open(info) as fh:
        raw = fh.read(MAX_XML_BYTES + 1)
    if len(raw) > MAX_XML_BYTES:
        raise ValueError(f"{name} larger than {MAX_XML_BYTES // (1024 * 1024)} MB")
    if _ENTITY_DECL.search(raw[:65536]):
        raise ValueError(f"{name}: XML entity declarations are not permitted")
    return ET.fromstring(raw)


def _rgb_from_hex(val: str | None) -> tuple[float, float, float] | None:
    if not val or not _HEX_RGB.match(val):
        return None
    return (int(val[0:2], 16) / 255.0, int(val[2:4], 16) / 255.0, int(val[4:6], 16) / 255.0)


def _run_text(run: ET.Element, include_del: bool = False) -> str:
    parts: list[str] = []
    for node in run:
        tag = _local(node.tag)
        if tag == "t" or (include_del and tag == "delText"):
            if node.text:
                parts.append(node.text)
        elif tag == "tab":
            parts.append("\t")
        elif tag in ("br", "cr"):
            parts.append("\n")
    return "".join(parts)


def _run_hidden_reason(rpr: ET.Element | None) -> tuple[str | None, float, tuple[float, float, float]]:
    """Inspect `<w:rPr>` for hidden-text formatting; returns (reason, size_pt, rgb)."""
    size_pt = 11.0
    rgb = (0.0, 0.0, 0.0)
    if rpr is None:
        return None, size_pt, rgb
    reasons: list[str] = []
    for prop in rpr:
        tag = _local(prop.tag)
        val = _attr(prop, "val")
        if tag in ("vanish", "webHidden"):
            if val is None or val.lower() not in ("0", "false", "off"):
                reasons.append(f"DOCX hidden run ({tag})")
        elif tag == "sz" and val and val.isdigit():
            size_pt = int(val) / 2.0
            if size_pt <= 2.0:
                reasons.append(f"tiny text ({size_pt:.1f}pt) in DOCX")
        elif tag == "color":
            parsed = _rgb_from_hex(val)
            if parsed is not None:
                rgb = parsed
                lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
                if lum >= 0.94:
                    reasons.append("white or near-white text in DOCX")
    return ("; ".join(reasons) if reasons else None), size_pt, rgb


def _extract_paragraph(p: ET.Element, source: str, spans: list[TextSpan], need_spans: bool) -> tuple[str, str]:
    """Return (visible_text, style_name) and append any hidden runs/deletions to `spans`."""
    style = ""
    ppr = _child(p, "pPr")
    if ppr is not None:
        pstyle = _child(ppr, "pStyle")
        if pstyle is not None:
            style = (_attr(pstyle, "val") or "").strip()

    visible_parts: list[str] = []
    hidden_buf: dict[str, list[str]] = {}
    del_parts: list[str] = []

    def walk_inline(node: ET.Element, in_del: bool = False) -> None:
        for child in node:
            tag = _local(child.tag)
            if tag == "r":
                if in_del:
                    txt = _run_text(child, include_del=True)
                    if txt:
                        del_parts.append(txt)
                    continue
                txt = _run_text(child, include_del=False)
                if not txt:
                    continue
                reason, _sz, _rgb = _run_hidden_reason(_child(child, "rPr"))
                if reason:
                    if need_spans:
                        hidden_buf.setdefault(reason, []).append(txt)
                else:
                    visible_parts.append(txt)
            elif tag == "del":
                walk_inline(child, in_del=True)
            elif tag in ("hyperlink", "ins", "sdt", "sdtContent", "smartTag", "fldSimple"):
                walk_inline(child, in_del=in_del)

    walk_inline(p)
    if need_spans:
        for reason, parts in hidden_buf.items():
            joined = _WS.sub(" ", "".join(parts)).strip()
            if joined:
                spans.append(TextSpan(text=joined, source=source, hidden_by=reason))
        if del_parts:
            deleted = _WS.sub(" ", "".join(del_parts)).strip()
            if deleted:
                spans.append(TextSpan(text=deleted, source=source, hidden_by="DOCX tracked deletion", soft=True))
    return _WS.sub(" ", "".join(visible_parts)).strip(), style


def _scan_part_hidden(root: ET.Element | None, source: str, spans: list[TextSpan]) -> None:
    """Scan header/footer XML for hidden spans (vanish, white, micro-font, tracked deletions)."""
    if root is None:
        return
    for el in root.iter():
        if _local(el.tag) == "p":
            _extract_paragraph(el, source, spans, need_spans=True)


def parse_docx(path: Path, *, need_images: bool = True, need_spans: bool = True) -> Document:
    from . import ParseError

    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ParseError(f"cannot read DOCX: {exc}") from exc
    if size > MAX_ARCHIVE_BYTES:
        raise ParseError(f"DOCX file larger than {MAX_ARCHIVE_BYTES // (1024 * 1024)} MB")

    doc = Document(path=str(path), format="docx")
    try:
        zf = zipfile.ZipFile(path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise ParseError(f"invalid DOCX archive: {exc}") from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_MEMBERS:
            doc.warnings.append(f"DOCX archive truncated after {MAX_ZIP_MEMBERS} entries")
            infos = infos[:MAX_ZIP_MEMBERS]

        try:
            root = _read_xml(zf, "word/document.xml")
        except (ValueError, ET.ParseError, KeyError, OSError) as exc:
            raise ParseError(f"cannot read word/document.xml: {exc}") from exc
        if root is None:
            raise ParseError("DOCX archive is missing word/document.xml")

        body = _child(root, "body")
        if body is None:
            raise ParseError("word/document.xml has no body element")

        section = "body"
        in_abstract = False
        abstract_parts: list[str] = []
        para_idx = 0
        tbl_idx = 0

        for child in body:
            tag = _local(child.tag)
            if tag == "p":
                para_idx += 1
                src = f"paragraph {para_idx}"
                text, style = _extract_paragraph(child, src, doc.spans, need_spans)
                if not text:
                    continue
                low_style = style.lower()
                is_heading = low_style.startswith(("heading", "title")) or (len(text) <= 80 and bool(
                    _REF_HEADING.match(text) or _ABSTRACT_HEADING.match(text) or _BODY_HEADING.match(text)
                    or _APPENDIX_HEADING.match(text)
                ))

                if doc.title is None and (low_style == "title" or (para_idx <= 4 and len(text) >= 12 and not _ABSTRACT_HEADING.match(text))):
                    doc.title = text

                if _ABSTRACT_HEADING.match(text):
                    in_abstract = True
                    section = "body"
                    continue
                if text.lower().startswith("abstract:") and len(text) > 15 and not doc.abstract:
                    body_abs = text.split(":", 1)[1].strip()
                    abstract_parts.append(body_abs)
                    doc.blocks.append(Block(text=text, section="body", source=src))
                    continue
                if _REF_HEADING.match(text):
                    in_abstract = False
                    section = "references"
                    continue
                if _APPENDIX_HEADING.match(text) and is_heading:
                    in_abstract = False
                    section = "appendix"
                    doc.blocks.append(Block(text=text, section=section, source=src))
                    continue
                if in_abstract and (is_heading or _BODY_HEADING.match(text)):
                    in_abstract = False
                if in_abstract:
                    abstract_parts.append(text)
                    doc.blocks.append(Block(text=text, section="body", source="abstract"))
                    continue

                doc.blocks.append(Block(text=text, section=section, source=src))

            elif tag == "tbl":
                tbl_idx += 1
                row_idx = 0
                for tr in child:
                    if _local(tr.tag) != "tr":
                        continue
                    row_idx += 1
                    row_src = f"table {tbl_idx}, row {row_idx}"
                    cells: list[str] = []
                    for tc in tr:
                        if _local(tc.tag) != "tc":
                            continue
                        cell_parts: list[str] = []
                        for p in tc:
                            if _local(p.tag) == "p":
                                ptxt, _ = _extract_paragraph(p, row_src, doc.spans, need_spans)
                                if ptxt:
                                    cell_parts.append(ptxt)
                        cells.append(" ".join(cell_parts).strip())
                    row_text = " | ".join(cells).strip()
                    if row_text and any(cells):
                        doc.blocks.append(Block(text=row_text, section=section, source=row_src))

        if abstract_parts:
            doc.abstract = " ".join(abstract_parts)

        # Comments, headers/footers, and metadata
        if need_spans:
            try:
                comments = _read_xml(zf, "word/comments.xml")
            except (ValueError, ET.ParseError, OSError):
                comments = None
            if comments is not None:
                for c_idx, c_el in enumerate(comments, start=1):
                    if _local(c_el.tag) != "comment":
                        continue
                    parts = ["".join(t.text or "" for t in p.iter() if _local(t.tag) == "t")
                             for p in c_el if _local(p.tag) == "p"]
                    ctext = _WS.sub(" ", " ".join(parts)).strip()
                    if ctext:
                        doc.spans.append(TextSpan(text=ctext, source=f"comment {c_idx}",
                                                  hidden_by="DOCX comment", soft=True))

            for info in infos:
                lower = info.filename.lower()
                if re.match(r"^word/(?:header|footer)\d*\.xml$", lower):
                    try:
                        _scan_part_hidden(_read_xml(zf, info.filename), info.filename, doc.spans)
                    except (ValueError, ET.ParseError, OSError):
                        continue

        # Document metadata (core.xml + custom.xml)
        for meta_name in ("docProps/core.xml", "docProps/custom.xml"):
            try:
                mroot = _read_xml(zf, meta_name)
            except (ValueError, ET.ParseError, OSError):
                mroot = None
            if mroot is None:
                continue
            for el in mroot:
                tag = _local(el.tag)
                val = _WS.sub(" ", "".join(el.itertext())).strip()
                if not val:
                    continue
                if tag == "title" and doc.title is None:
                    doc.title = val
                if tag == "creator" and "author" not in doc.metadata:
                    doc.metadata["author"] = val
                if need_spans and tag in ("title", "subject", "description", "keywords", "creator", "property"):
                    doc.spans.append(TextSpan(text=val, source=f"{meta_name}:{tag}",
                                              hidden_by=f"DOCX metadata ({tag})", soft=True))

        # Embedded images from word/media/
        if need_images:
            from ..images import IMAGE_SUFFIXES, _Budget, file_figures

            budget = _Budget()
            media_total = 0
            for info in infos:
                fname = info.filename
                if not fname.lower().startswith("word/media/"):
                    continue
                if not fname.lower().endswith(IMAGE_SUFFIXES):
                    continue
                if info.file_size > MAX_MEDIA_BYTES or media_total + info.file_size > MAX_MEDIA_BYTES:
                    doc.warnings.append(f"{fname}: skipped, media size limit reached")
                    continue
                try:
                    with zf.open(info) as fh:
                        raw = fh.read(MAX_MEDIA_BYTES + 1)
                except (OSError, zipfile.BadZipFile):
                    continue
                if len(raw) > MAX_MEDIA_BYTES:
                    continue
                media_total += len(raw)
                doc.figures.extend(file_figures(fname, raw, budget, doc.warnings))

    return doc
