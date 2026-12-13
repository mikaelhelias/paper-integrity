# SPDX-License-Identifier: AGPL-3.0-or-later
"""PDF parser.

Records readable paragraphs (for text detectors) and every painted text run with
the facts needed to judge visibility: colour, opacity, size, render mode,
position, clipping, what was painted underneath and on top, and the colour of the
rendered page under it. Also collects text that is never painted on the page but
is read by text-extraction tools: switched-off layers, ActualText replacements,
annotation notes, form fields, metadata and embedded files.
"""
from __future__ import annotations

import bisect
import difflib
import html
import re
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf

from ..images import pdf_figures
from ..model import Block, Document, TextSpan
from ..textutil import contrast, join_lines, letters, normalize, to_rgb
from .vectors import extract_page_vectors

_REF_HEADING = re.compile(
    r"^\s*(?:\d+\.?|[IVX]+\.?)?\s*(?:references|bibliography|literature cited|works cited|reference list|r e f e r e n c e s)\s*$",
    re.I,
)
_APPENDIX_HEADING = re.compile(
    r"^\s*(?:[A-H](?:\.\d+)*\.?\s+)?(?:appendix|appendices|supplementary (?:material|information)|supporting information)\b",
    re.I,
)
_ABSTRACT = re.compile(r"^(?:a\s?b\s?s\s?t\s?r\s?a\s?c\s?t|summary)\b[\s.:\-]*(.*)$", re.I | re.S)
_BAD_TITLE = re.compile(r"\.(?:docx?|pdf|tex|dvi|rtf)$|^microsoft word|^untitled|^title$", re.I)
_XML_TAG = re.compile(r"<[^>]+>")
_END_PUNCT = re.compile(r"[.)\d]\s*$")
_ARXIV_STAMP = re.compile(r"^arxiv:\s*\d{4}\.\d{4,5}", re.I)
_TITLE_WORD = re.compile(r"[^\W\d_]{3,}")
_TITLE_DOI = re.compile(r"\bDOI:?\s*10\.\S+\s*", re.I)
_NOT_TITLE = re.compile(
    r"https?:|www\.|\S@\S+\.\w{2,}\b|©|\bissn\b|^(?:vol|volume|journal of|frontiers in|international journal)\b"
    r"|\b(?:received|accepted|published|revised):", re.I)
_FUNCTION_WORD = re.compile(r"\b(?:of|in|the|by|via|for|on|with)\b")
_XMP_DOI = re.compile(
    r"<(?:prism:doi|crossmark:doi|pdfx:doi)>\s*(?:doi:\s*)?(10\.\d{4,9}/[^<\s]+)|\bprism:doi=\"\s*(?:doi:\s*)?(10\.\d{4,9}/[^\"\s]+)", re.I)
_PROSE_WORD = re.compile(r"[A-Za-z]{3,}")
_VOWEL = re.compile(r"[aeiouy]", re.I)

WHITE = (1.0, 1.0, 1.0)
_MIN_FILL_AREA = 4.0  # pt²; smaller fills cannot hide a readable glyph
_CHECK_CONTRAST = 1.6  # spans below this contrast against the assumed background are checked on the rendered page
_MAX_EMBEDDED_BYTES = 2 * 1024 * 1024
_MAX_EMBEDDED_FILES = 100
_MAX_RENDER_PIXELS = 12_000_000  # ~36 MB RGB cap per rendered clip
_HIDDEN_ANNOT = pymupdf.PDF_ANNOT_IS_HIDDEN | pymupdf.PDF_ANNOT_IS_NO_VIEW


def parse_pdf(path: Path, *, need_images: bool = True, need_spans: bool = True,
              need_vectors: bool = True) -> Document:
    from . import ParseError

    try:
        pdf = pymupdf.open(path)
    except Exception as exc:  # corrupt or not a PDF
        raise ParseError(f"cannot open PDF: {exc}") from exc
    with pdf:
        if pdf.needs_pass and not pdf.authenticate(""):
            raise ParseError("PDF is password-protected")
        doc = Document(
            path=str(path),
            format="pdf",
            page_count=pdf.page_count,
            metadata={k: v for k, v in (pdf.metadata or {}).items() if v},
        )
        if need_spans:
            _read_document_channels(pdf, doc)
            work, off_layers = _with_all_layers_on(pdf, doc)
        else:
            work, off_layers = pdf, set()
        try:
            section = "body"
            first_page_spans: list[tuple[float, str]] = []
            for pno, page in enumerate(work, start=1):
                lines: list[tuple[float, float, float, float]] = []
                try:
                    section = _read_blocks(page, pno, doc, section, lines, first_page_spans if pno == 1 else None)
                except Exception as exc:
                    doc.warnings.append(f"page {pno}: text extraction failed ({exc})")
                page_drawings = None
                if need_spans or need_vectors:
                    try:
                        page_drawings = page.get_drawings()
                    except Exception as exc:
                        doc.warnings.append(f"page {pno}: vector drawing extraction failed ({exc})")
                if need_vectors and page_drawings:
                    try:
                        doc.series.extend(extract_page_vectors(page_drawings, pno))
                    except Exception as exc:
                        doc.warnings.append(f"page {pno}: vector series analysis failed ({exc})")
                if not need_spans:
                    continue
                try:
                    doc.spans.extend(_read_spans(page, pno, lines, off_layers, drawings=page_drawings))
                except Exception as exc:
                    doc.warnings.append(f"page {pno}: painted-text analysis failed ({exc})")
                try:
                    doc.spans.extend(_actualtext(page, pno))
                    doc.spans.extend(_annotations(page, pno))
                except Exception as exc:
                    doc.warnings.append(f"page {pno}: annotation/ActualText analysis failed ({exc})")
        finally:
            if work is not pdf:
                work.close()
        doc.title = _title(doc.metadata.get("title"), first_page_spans)
        if doi := xmp_doi(pdf):
            doc.metadata["xmp_doi"] = doi
        doc.abstract = _abstract(doc.blocks)
        if need_images:
            try:
                doc.figures = pdf_figures(pdf, warnings=doc.warnings, origin=str(path))
            except Exception as exc:
                doc.warnings.append(f"images could not be read ({exc})")
    if not doc.blocks:
        doc.warnings.append("no extractable text: the PDF may be a scan without a text layer")
    return doc


# Layers -------------------------------------------------------------------------

def _with_all_layers_on(pdf, doc: Document):
    """An in-memory copy with every optional-content layer switched on, plus the names
    of the layers that were off. Returns (pdf, set()) when no layer is off."""
    try:
        ocgs = pdf.get_ocgs() or {}
    except Exception:
        return pdf, set()
    off_items = [(xref, v.get("name") or f"OCG-{xref}") for xref, v in ocgs.items() if not v.get("on", True)]
    if not off_items:
        return pdf, set()
    on_names = {v.get("name") or "" for v in ocgs.values() if v.get("on", True)}
    copy = pymupdf.open("pdf", pdf.tobytes())
    off: set[str] = set()
    for xref, name in off_items:
        # If an ON layer shares the exact name, rename the OFF OCG in the analysis copy so
        # its spans are still uniquely attributable in get_texttrace().
        if name in on_names:
            unique = f"{name} [off#{xref}]"
            try:
                copy.xref_set_key(int(xref), "Name", f"({unique})")
                name = unique
            except Exception:
                continue
        off.add(name)
    if not off:
        copy.close()
        return pdf, set()
    cat = copy.pdf_catalog()
    copy.xref_set_key(cat, "OCProperties/D/OFF", "[]")
    if copy.xref_get_key(cat, "OCProperties/D/BaseState")[1] == "/OFF":
        copy.xref_set_key(cat, "OCProperties/D/BaseState", "/ON")
    doc.warnings.append(f"switched-off layers analysed: {', '.join(sorted(off))}")
    return copy, off


# Readable text ----------------------------------------------------------------

_LETTER_HEADING = re.compile(r"^[A-H](?:\.\d+)*\.?\s+[A-Z][A-Za-z\-]+(?:\s+[A-Za-z\-]+){0,7}$")
_CAPTION = re.compile(r"^(?:Figure|Fig\.|Table|Algorithm|Listing)\s+[A-Z]?\d+[.:]", re.I)


def _ends_references(first: str, block_lines: int, previous: Block | None) -> bool:
    """An appendix heading or a caption after the reference list."""
    if _APPENDIX_HEADING.match(first) or _CAPTION.match(first):
        return True
    previous_closed = previous is None or bool(_END_PUNCT.search(previous.text))
    return block_lines <= 3 and len(first) <= 60 and previous_closed and bool(_LETTER_HEADING.match(first))


def _larger_than_references(doc: Document, size: float, head: str, n_lines: int) -> bool:
    """A short block in a font clearly larger than the reference entries: a heading."""
    sizes = [b.size for b in doc.blocks[-60:] if b.section == "references" and b.size and len(b.text) > 40]
    if len(sizes) < 3 or n_lines > 3 or len(head) > 80:
        return False
    return size >= statistics.median(sizes) + 1.5


def _line_size(line: dict) -> float:
    return max((s.get("size", 0.0) for s in line.get("spans", []) if s.get("text", "").strip()), default=0.0)


def _fragmented(blocks: list[dict]) -> bool:
    """Pages whose producer wrote every word (or a few) as its own text block."""
    filled = [b for b in blocks if any(s.get("text", "").strip() for ln in b.get("lines", []) for s in ln.get("spans", []))]
    if len(filled) < 60:
        return False
    words = [len(" ".join(s.get("text", "") for ln in b["lines"] for s in ln.get("spans", [])).split()) for b in filled]
    multi_line = sum(1 for b in filled if len(b["lines"]) > 1)
    # Tables and figure labels also give many short blocks, but next to ordinary paragraphs.
    return statistics.median(words) <= 2 and multi_line <= 0.03 * len(filled)


def _regroup(blocks: list[dict]) -> list[dict]:
    """Rebuild lines and paragraphs from word-level blocks, in their reading order: a piece
    on the same baseline right after the previous one continues the line; a piece just
    below, at the paragraph's margin and in the same font size, starts its next line."""
    paragraphs: list[dict[str, Any]] = []
    para: dict[str, Any] | None = None
    for b in blocks:
        for line in b.get("lines", []):
            text = "".join(s.get("text", "") for s in line.get("spans", []))
            if not text.strip():
                continue
            x0, y0, x1, y1 = line["bbox"]
            size = _line_size(line) or (y1 - y0)
            if para is not None:
                last = para["lines"][-1]
                lx0, ly0, lx1, ly1 = last["bbox"]
                overlap = min(y1, ly1) - max(y0, ly0)
                min_h = min(y1 - y0, ly1 - ly0)
                if min_h > 0 and overlap >= 0.5 * min_h and lx1 - 1 <= x0 <= lx1 + 3 * size:
                    gap = " " if x0 - lx1 > size * 0.15 else ""
                    last["spans"].append({"text": gap + text, "size": size})
                    last["bbox"] = (lx0, min(y0, ly0), max(x1, lx1), max(y1, ly1))
                    para["bbox"] = _union(para["bbox"], last["bbox"])
                    continue
                below = y0 > ly0 + 0.5 * size and -0.3 * size <= y0 - ly1 < 0.9 * size  # line boxes may overlap a little
                if (below and abs(size - para["size"]) <= 0.6
                        and abs(x0 - para["bbox"][0]) <= 25):
                    para["lines"].append({"bbox": (x0, y0, x1, y1), "spans": [{"text": text, "size": size}]})
                    para["bbox"] = _union(para["bbox"], (x0, y0, x1, y1))
                    continue
            para = {"type": 0, "bbox": (x0, y0, x1, y1), "size": size,
                    "lines": [{"bbox": (x0, y0, x1, y1), "spans": [{"text": text, "size": size}]}]}
            paragraphs.append(para)
    return paragraphs


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _read_blocks(page, pno: int, doc: Document, section: str, lines_out: list, first_page_spans) -> str:
    data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    raw = [b for b in data.get("blocks", []) if b.get("type") == 0]
    for b in raw:
        for line in b.get("lines", []):
            lines_out.append(tuple(line["bbox"]))
            if first_page_spans is not None and abs(line.get("dir", (1.0, 0.0))[0]) > 0.9:  # horizontal text only
                for s in line.get("spans", []):
                    if s.get("text", "").strip():
                        first_page_spans.append((round(s.get("size", 0.0), 1), s["text"].strip()))
    for b in _regroup(raw) if _fragmented(raw) else raw:
        size = max((_line_size(line) for line in b.get("lines", [])), default=0.0)
        lines, boxes = [], []
        for line in b.get("lines", []):
            text = "".join(s.get("text", "") for s in line.get("spans", []))
            if text.strip():
                lines.append(text)
                boxes.append((text, tuple(round(v, 1) for v in line["bbox"])))
        if not lines:
            continue
        first = lines[0].strip()
        # A heading's label and words can be separate lines of one block ("A" / "Appendix").
        head = normalize(" ".join(lines)) if len(lines) <= 3 and sum(len(x) for x in lines) <= 80 else first
        if section == "body" and (_REF_HEADING.match(first) or _REF_HEADING.match(head)):
            section = "references"
        elif section == "references" and (
            _ends_references(head, len(lines), doc.blocks[-1] if doc.blocks else None)
            or _larger_than_references(doc, size, head, len(lines))
        ):
            section = "appendix"
        doc.blocks.append(
            Block(
                text=join_lines(lines),
                page=pno,
                bbox=tuple(round(v, 1) for v in b["bbox"]),
                section=section,
                lines=boxes if section == "references" else [],
                size=round(size, 1),
            )
        )
    return section


def xmp_doi(pdf) -> str | None:
    """The DOI in the metadata record of a PDF, where the publisher put one."""
    m = _XMP_DOI.search(pdf.get_xml_metadata() or "")
    return html.unescape(m.group(1) or m.group(2)) if m else None


def title_of(pdf) -> str | None:
    """The title of an open PDF, from its metadata and first page, without reading the rest."""
    spans = [(round(s.get("size", 0.0), 1), s["text"].strip())
             for b in pdf[0].get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]
             for line in b.get("lines", []) if abs(line.get("dir", (1.0, 0.0))[0]) > 0.9
             for s in line.get("spans", []) if s.get("text", "").strip()]
    return _title((pdf.metadata or {}).get("title"), spans)


def _title_words(text: str) -> list[str]:
    return [w.lower() for w in _TITLE_WORD.findall(text)]


def _printed_title(spans: list[tuple[float, str]]) -> str | None:
    """The largest text of the first page that reads like a title: not a masthead, a date line,
    an article type or a list of authors."""
    for size in sorted({s for s, _ in spans}, reverse=True):
        runs: list[list[str]] = [[]]
        for s, text in spans:
            if abs(s - size) <= 0.3:
                runs[-1].append(text)
            elif len(text) > 4 or (len(text) == 4 and s >= size * 0.75):  # sub- and superscripts do not end a title
                runs.append([])
        for run in runs:
            text = _TITLE_DOI.sub("", normalize(" ".join(run))).strip()
            commas = text.count(",")
            if commas >= 3 and len(_title_words(text)) <= 3.5 * (commas + 1) and not _FUNCTION_WORD.search(text):
                continue  # names
            if len(text) >= 25 and len(_title_words(text)) >= 4 and not _NOT_TITLE.search(text):
                return text[:300]
    return None


def _title(meta_title: str | None, spans: list[tuple[float, str]]) -> str | None:
    """The title field of the file when the first page prints it, else the title as printed. The
    field often holds the publisher's file name, or the title of the article a layout was made from."""
    meta = normalize(html.unescape(meta_title)) if meta_title else ""
    if len(meta) < 10 or _BAD_TITLE.search(meta):
        meta = ""
    # arXiv's margin stamp ("arXiv:2401.00001v2 [cs.CL] 16 Dec 2024") is often the largest text.
    spans = [(size, text) for size, text in spans if not _ARXIV_STAMP.match(text)]
    if not spans:
        return meta or None
    own = _title_words(_XML_TAG.sub("", meta))
    page = set(_title_words(" ".join(text for _, text in spans)))
    if len(own) >= 3 and sum(w in page for w in own) >= 0.7 * len(own):
        return meta
    if printed := _printed_title(spans):
        return printed
    if len(own) >= 4:
        return meta
    biggest = max(size for size, _ in spans)
    return normalize(" ".join(text for size, text in spans if size == biggest))[:300] or meta or None


def _abstract(blocks: list[Block]) -> str | None:
    early = [b for b in blocks if (b.page or 1) <= 2]
    for i, b in enumerate(early):
        m = _ABSTRACT.match(normalize(b.text))
        if not m:
            continue
        rest = m.group(1).strip()
        if len(rest) < 40 and i + 1 < len(early):
            rest = (rest + " " + normalize(early[i + 1].text)).strip()
        return rest[:3000] or None
    return None


# Painted text -----------------------------------------------------------------

def _box_like(drawing: dict) -> bool:
    """Filled paths that are rectangles (or quads); other shapes are judged by bounding box poorly."""
    items = drawing.get("items") or []
    if not items:
        return False
    kinds = {it[0] for it in items}
    if kinds <= {"re", "qu"}:
        return True
    return kinds <= {"l"} and len(items) <= 4


def _same_rect(a: pymupdf.Rect, b: pymupdf.Rect, tol: float = 1.0) -> bool:
    return (abs(a.x0 - b.x0) <= tol and abs(a.y0 - b.y0) <= tol
            and abs(a.x1 - b.x1) <= tol and abs(a.y1 - b.y1) <= tol)


def _paint_fills(page, drawings: list[dict[str, Any]] | None = None) -> list[tuple[int, pymupdf.Rect, str, tuple | None]]:
    """Opaque fills in paint order: (seqno, rect, 'image'|'fill', rgb).

    Shadings and masked (partly transparent) images are left out: their visible
    extent and opacity are unknown, so they can neither hide text nor serve as a
    known background.
    """
    drawings_by_seq = {}
    for d in (drawings if drawings is not None else page.get_drawings()):
        if d.get("fill") is not None and d.get("seqno") is not None:
            drawings_by_seq[d["seqno"]] = d
    masked = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info() if i.get("has-mask")]
    limit = abs(page.rect) * 4  # larger boxes are unbounded (clipped) paint operations
    fills: list[tuple[int, pymupdf.Rect, str, tuple[float, float, float] | None]] = []
    for seq, (kind, box) in enumerate(page.get_bboxlog()):
        if kind in ("fill-image", "fill-imgmask"):
            rect = pymupdf.Rect(box)
            if rect.is_infinite or abs(rect) > limit or any(_same_rect(rect, m) for m in masked):
                continue
            if rect.width * rect.height >= _MIN_FILL_AREA:
                fills.append((seq, rect, "image", None))
        elif kind == "fill-path":
            d = drawings_by_seq.get(seq)
            if d is None or not _box_like(d):
                continue
            fill_op = d.get("fill_opacity")
            if (1.0 if fill_op is None else float(fill_op)) < 0.95:
                continue
            rect = pymupdf.Rect(d["rect"])
            if rect.is_infinite or abs(rect) > limit:
                continue
            if rect.width * rect.height >= _MIN_FILL_AREA:
                fills.append((seq, rect, "fill", to_rgb(d["fill"])))
    return fills


def _contains(outer: pymupdf.Rect, inner: pymupdf.Rect, tol: float = 1.0) -> bool:
    return (
        outer.x0 - tol <= inner.x0
        and outer.y0 - tol <= inner.y0
        and outer.x1 + tol >= inner.x1
        and outer.y1 + tol >= inner.y1
    )


def _contains_point(outer, x: float, y: float, tol: float = 0.0) -> bool:
    return outer[0] - tol <= x <= outer[2] + tol and outer[1] - tol <= y <= outer[3] + tol


def _trace_text(span: dict) -> str:
    """Characters of a text-trace span, with spaces restored where glyphs are set apart."""
    size = float(span.get("size") or 10.0)
    out: list[str] = []
    prev = None
    for c in span.get("chars", ()):
        code, bbox = c[0], c[3]
        if code <= 0 or code > 0x10FFFF:
            continue
        if prev is not None and out and out[-1] != " " and code != 32:
            gap = bbox[0] - prev[2]
            new_line = abs(bbox[1] - prev[1]) > size * 0.5
            if gap > size * 0.15 or new_line:
                out.append(" ")
        out.append(chr(code))
        prev = bbox
    return "".join(out)


class _LineIndex:
    """Line boxes of the extracted (clipped) text, for 'is this glyph in the readable text?'."""

    def __init__(self, lines: list[tuple[float, float, float, float]]):
        self.lines = sorted(lines, key=lambda r: r[1])
        self.y0s = [r[1] for r in self.lines]
        self.max_h = max((r[3] - r[1] for r in self.lines), default=60.0)

    def covers(self, x: float, y: float) -> bool:
        hi = bisect.bisect_right(self.y0s, y + 1.0)
        lo = max(0, hi - 400)
        y_cut = y - max(60.0, self.max_h + 2.0)
        lines = self.lines
        for idx in range(hi - 1, lo - 1, -1):
            r = lines[idx]
            if r[1] < y_cut:
                break
            if _contains_point(r, x, y, tol=1.0):
                return True
        return False


def _clipped(span: dict, index: _LineIndex) -> bool:
    centres = [((c[3][0] + c[3][2]) / 2, (c[3][1] + c[3][3]) / 2) for c in span.get("chars", ()) if c[0] > 32]
    if not centres:
        return False
    inside = sum(index.covers(x, y) for x, y in centres)
    return inside / len(centres) < 0.5


def _read_spans(page, pno: int, lines, off_layers: set[str],
                drawings: list[dict[str, Any]] | None = None) -> list[TextSpan]:
    fills = _paint_fills(page, drawings=drawings)
    seqs = [f[0] for f in fills]
    areas = (page.cropbox, page.rect)  # text-trace boxes are unrotated; accept either frame
    index = _LineIndex(lines)
    out: list[TextSpan] = []
    for s in page.get_texttrace():
        if s.get("type") == 2:  # text used only as a clipping path
            continue
        text = _trace_text(s)
        if not text.strip():
            continue
        r = pymupdf.Rect(s["bbox"])
        seq = s.get("seqno", 0)
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2

        background = "page"
        background_color: tuple[float, float, float] | None = WHITE
        idx = bisect.bisect_left(seqs, seq)
        for j in range(idx - 1, -1, -1):
            f_seq, f_rect, f_kind, f_rgb = fills[j]
            if _contains_point(f_rect, cx, cy):
                background, background_color = f_kind, f_rgb
                break

        covered_by = None
        for j in range(idx, len(fills)):
            f_seq, f_rect, f_kind, _ = fills[j]
            if f_seq > seq and _contains(f_rect, r):
                covered_by = f_kind
                break

        on_page = any(_contains_point(a, cx, cy) for a in areas)
        invisible = s.get("type") == 3
        layer = s.get("layer") or None
        out.append(
            TextSpan(
                text=text,
                page=pno,
                bbox=(r.x0, r.y0, r.x1, r.y1),
                seqno=seq,
                size=float(s.get("size", 10.0)),
                color=to_rgb(s.get("color")),
                opacity=float(s.get("opacity", 1.0) if s.get("opacity") is not None else 1.0),
                invisible=invisible,
                on_page=on_page,
                background=background,
                background_color=background_color,
                covered_by=covered_by,
                clipped=on_page and not invisible and _clipped(s, index),
                layer=layer if layer in off_layers else None,
            )
        )
    _sample_rendered_colours(page, out)
    return out


_RENDER_DPI = 144
_INK_SHARE = 0.03  # share of pixels in the text box with the text's colour when the glyphs are visible


def _sample_rendered_colours(page, spans: list[TextSpan]) -> None:
    """Check text against the rendered page.

    For text whose colour is close to its assumed background, or which sits on an image:
    record the typical colour of the rendered page under it. For text that a shape or
    image seems to cover: look for the text's ink; if it is visible, the cover is clipped
    or transparent and the text is not covered.
    """
    if page.rotation:
        return
    colour_check = [
        s
        for s in spans
        if not s.invisible
        and (s.background == "image" or contrast(s.color, s.background_color or WHITE) < _CHECK_CONTRAST)
    ]
    cover_check = [s for s in spans if s.covered_by and not s.invisible and s.opacity >= 0.1]
    if not colour_check and not cover_check:
        return
    # Clip rendering to the union bbox of checked spans and cap total pixels to avoid OOM on giant MediaBoxes.
    clip = pymupdf.Rect()
    for s in colour_check + cover_check:
        if s.bbox:
            clip |= pymupdf.Rect(s.bbox)
    clip = (clip + (-2, -2, 2, 2)) & page.rect
    if clip.is_empty:
        return
    scale = _RENDER_DPI / 72.0
    est_pixels = max(1.0, clip.width * scale) * max(1.0, clip.height * scale)
    if est_pixels > _MAX_RENDER_PIXELS:
        scale *= (_MAX_RENDER_PIXELS / est_pixels) ** 0.5
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip, alpha=False, annots=False)
    w, h, n = pix.width, pix.height, pix.n
    if w == 0 or h == 0:
        return
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w, n)
    if n >= 3:
        rgb = arr[:, :, :3].astype(np.float32) * (1.0 / 255.0)
    else:
        rgb = np.repeat(arr[:, :, :1].astype(np.float32) * (1.0 / 255.0), 3, axis=2)
    ox, oy = clip.x0, clip.y0

    def sample(s: TextSpan, nx: int, ny: int) -> np.ndarray | None:
        if not s.bbox:
            return None
        x0, y0, x1, y1 = s.bbox
        ys = _grid((y0 - oy) * scale, (y1 - oy) * scale, h, ny)
        xs = _grid((x0 - ox) * scale, (x1 - ox) * scale, w, nx)
        if not ys or not xs:
            return None
        return rgb[np.ix_(ys, xs)].reshape(-1, 3)

    for s in colour_check:
        pts = sample(s, 12, 4)
        if pts is not None and len(pts):
            med = np.median(pts, axis=0)
            s.rendered_color = (float(med[0]), float(med[1]), float(med[2]))
    for s in cover_check:
        pts = sample(s, 60, 8)
        if pts is None or not len(pts):
            continue
        col = np.array(s.color, dtype=np.float32)
        dist2 = np.sum((pts - col) ** 2, axis=1)
        ink = float(np.mean(dist2 < 0.06))
        if _INK_SHARE <= ink <= 0.9:  # glyphs show; an all-ink box is a cover in the text's own colour
            s.covered_by = None


def _grid(lo: float, hi: float, limit: int, count: int) -> list[int]:
    lo, hi = max(0.0, lo), min(float(limit - 1), hi)
    if hi < lo:
        return []
    if hi - lo < 1:
        return [int((lo + hi) / 2)]
    step = (hi - lo) / count
    return sorted({int(lo + step * (i + 0.5)) for i in range(count)})


# Text read by tools but not painted as seen ---------------------------------------

# soft hyphens, zero-width characters and control characters that publishers put in ActualText
_INVISIBLE = re.compile("[" + "".join(map(chr, (0xAD, 0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF))) + "\x00-\x1f]")
_BREAKS = re.compile("[\\s\\-" + "".join(map(chr, (0x2010, 0x2011))) + "]+")  # spaces and hyphens


def _words(text: str) -> list[str]:
    return [w for w in (_INVISIBLE.sub("", t) for t in text.split()) if w]


def _actualtext(page, pno: int) -> list[TextSpan]:
    """Text that ActualText substitutes for the displayed glyphs during extraction."""
    try:
        contents = page.read_contents() or b""
        if b"ActualText" not in contents and not page.get_xobjects():
            return []
    except Exception:
        pass
    shown = page.get_text("text", flags=pymupdf.TEXTFLAGS_TEXT | pymupdf.TEXT_IGNORE_ACTUALTEXT)
    extracted = page.get_text("text", flags=pymupdf.TEXTFLAGS_TEXT)
    return [TextSpan(text=payload, page=pno, soft=not _prose_like(payload),
                     hidden_by="replacement text for extraction (ActualText) differs from the displayed text")
            for payload in replacements(shown, extracted)]


def replacements(shown_text: str, extracted_text: str) -> list[str]:
    """Runs of extracted text that the displayed text does not contain. Publishers use ActualText
    to join words and links broken across lines (soft hyphens, zero-width spaces) and to label
    linked figure references and logos; such replacements say nothing the page does not show
    and are left out."""
    shown, extracted = _words(shown_text), _words(extracted_text)
    if shown == extracted:
        return []
    displayed = _BREAKS.sub("", " ".join(shown))
    out = []
    matcher = difflib.SequenceMatcher(a=shown, b=extracted, autojunk=False)
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op not in ("insert", "replace"):
            continue
        payload = " ".join(extracted[b0:b1])
        if _BREAKS.sub("", payload) == _BREAKS.sub("", " ".join(shown[a0:a1])):
            continue  # the displayed words, broken differently
        if not _prose_like(payload) and all(_BREAKS.sub("", w) in displayed or w.lower().endswith("logo")
                                            for w in extracted[b0:b1]):
            continue  # figure references, years and logo names that the page shows anyway
        if letters(payload) >= 3:
            out.append(payload)
    return out


_TEX = re.compile(r"\\[A-Za-z]{2,}|[_^]\{")


def _prose_like(text: str) -> bool:
    """Running words rather than formula source or glyph names (ActualText for equations,
    ligatures and symbols is common and harmless)."""
    if _TEX.search(text):
        return False
    words = {w.lower() for w in _PROSE_WORD.findall(text) if _VOWEL.search(w)}
    return len(words) >= 4 and letters(text) >= 20


def _annotations(page, pno: int) -> list[TextSpan]:
    out = []
    for annot in page.annots() or []:
        info = annot.info or {}
        hidden = bool(annot.flags & _HIDDEN_ANNOT)
        kind = annot.type[1] if annot.type else "annotation"
        texts = [info.get("content") or "", info.get("subject") or ""]
        if kind == "FreeText" and not hidden:
            texts = [info.get("subject") or ""]  # FreeText content is painted on the page
        for text in texts:
            if letters(text) >= 3:
                reason = f"hidden annotation ({kind})" if hidden else f"annotation note ({kind}), shown only when opened"
                out.append(TextSpan(text=text, page=pno, bbox=tuple(annot.rect), hidden_by=reason, soft=True))
    hidden_widget_xrefs = {
        a.xref for a in page.annots(types=[pymupdf.PDF_ANNOT_WIDGET]) or [] if a.flags & _HIDDEN_ANNOT
    }
    for widget in page.widgets() or []:
        hidden = widget.xref in hidden_widget_xrefs
        label = widget.field_label or ""
        if letters(label) >= 3:
            out.append(TextSpan(text=label, page=pno, bbox=tuple(widget.rect), hidden_by="form field tooltip", soft=True))
        value = widget.field_value if isinstance(widget.field_value, str) else ""
        if hidden and letters(value) >= 3:
            out.append(TextSpan(text=value, page=pno, bbox=tuple(widget.rect), hidden_by="hidden form field", soft=True))
    return out


def _read_document_channels(pdf, doc: Document) -> None:
    """Metadata and embedded files: read by many tools, never shown on a page."""
    for key, value in (pdf.metadata or {}).items():
        if isinstance(value, str) and letters(value) >= 3 and key not in ("format", "encryption", "creationDate", "modDate"):
            doc.spans.append(TextSpan(text=value, hidden_by=f"document metadata ({key})", soft=True))
    try:
        xmp = (pdf.get_xml_metadata() or "")[:500_000]
    except Exception:
        xmp = ""
    if xmp:
        text = normalize(_XML_TAG.sub(" ", xmp))
        if letters(text) >= 3:
            doc.spans.append(TextSpan(text=text, hidden_by="document metadata (XMP)", soft=True))
    try:
        names = pdf.embfile_names()[:_MAX_EMBEDDED_FILES]
    except Exception:
        names = []
    for name in names:
        try:
            info = pdf.embfile_info(name)
            label = " ".join(filter(None, [info.get("filename"), info.get("description")]))
            if letters(label) >= 3:
                doc.spans.append(TextSpan(text=label, hidden_by=f"embedded file name ({name})", soft=True))
            declared_size = info.get("size") or 0
            raw_len = info.get("length") or 0
            if declared_size > _MAX_EMBEDDED_BYTES or raw_len > _MAX_EMBEDDED_BYTES:
                continue
            raw_bytes = pdf.embfile_get(name)
            if len(raw_bytes) > _MAX_EMBEDDED_BYTES:
                continue
            if b"\x00" in raw_bytes[:512]:
                try:
                    text = raw_bytes.decode("utf-16")
                except UnicodeDecodeError:
                    continue
            else:
                text = raw_bytes.decode("utf-8")
        except Exception:  # binary content or unreadable entry
            continue
        if letters(text) >= 3:
            doc.spans.append(TextSpan(text=text[:20000], hidden_by=f"embedded file ({name})", soft=True))
