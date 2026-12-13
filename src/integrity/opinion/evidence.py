# SPDX-License-Identifier: AGPL-3.0-or-later
"""The evidence sent for a second opinion: the findings, crops of the image panels they
name, and the text of the pages they are on (which holds the figure legends).

Nothing else of the paper is sent. Panels of other papers in a review collection are
named but not sent, since they belong to other files.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_FINDINGS = 12  # findings sent per paper, strongest first
MAX_PANELS = 16  # panel crops sent per paper
MAX_PAGES = 6  # pages whose text is sent
PAGE_CHARS = 8000  # text sent per page
TEXT_CHARS = 12000  # text sent for papers without pages (LaTeX source, plain text)
PANEL_SIDE = 1200  # longer side of a source image file sent as a panel, in pixels
BOX_SIDE = 800  # longer side of the matched area in a PDF crop, in pixels
CROP_SIDE = 1568  # longest side of a whole PDF crop; the API scales larger images down
MAX_DPI = 1200  # resolution limit for rendering a crop (tiny panels stay below BOX_SIDE)
MARGIN = 0.3  # context shown around the matched area, as a share of its size on each side
MIN_MARGIN_PT = 18  # at least this much context, in points (enough for a lane or panel label)
OUTLINE = (220, 30, 30)  # colour of the line drawn around the matched area
OUTLINE_PX = 3
LIST_ITEMS = 8  # items kept from each list in a finding's details
STRING_CHARS = 600  # characters kept from each string in a finding's details

IMAGE_CATEGORIES = {"image_duplication", "image_reuse_across_papers", "background_edit", "ai_image_metadata",
                    "blot_background_painted", "blot_background_cloned", "blot_background_reuse"}


@dataclass
class Panel:
    finding: str  # finding id, e.g. "F2"
    label: str  # e.g. "F2 panel 1"
    where: str  # page and box, or file name
    png: bytes
    outlined: bool = False  # a PDF crop: the matched area is outlined, with page context around it


@dataclass
class Evidence:
    """What one paper sends: findings with ids, panel crops and page text."""

    findings: list[dict[str, Any]] = field(default_factory=list)
    panels: list[Panel] = field(default_factory=list)
    pages: dict[int, str] = field(default_factory=dict)
    text: str = ""  # papers without pages
    not_sent: list[str] = field(default_factory=list)  # panels named but not sent, and why

    def describe(self) -> str:
        parts = [f"{len(self.findings)} finding{'s' if len(self.findings) != 1 else ''}"]
        if self.panels:
            parts.append(f"{len(self.panels)} panel crop{'s' if len(self.panels) != 1 else ''}")
        if self.pages:
            parts.append(f"the text of page{'s' if len(self.pages) != 1 else ''} "
                         + ", ".join(str(p) for p in sorted(self.pages)))
        elif self.text:
            parts.append(f"{len(self.text)} characters of the paper's text")
        return ", ".join(parts)


def _trim(value: Any) -> Any:
    if isinstance(value, str):
        return value if len(value) <= STRING_CHARS else value[:STRING_CHARS] + "…"
    if isinstance(value, list):
        return [_trim(v) for v in value[:LIST_ITEMS]] + ([f"… {len(value) - LIST_ITEMS} more"] if len(value) > LIST_ITEMS else [])
    if isinstance(value, dict):
        return {k: _trim(v) for k, v in value.items()}
    return value


def graded_findings(report: dict[str, Any]) -> list[dict[str, Any]]:
    """The graded findings of a report, strongest first (the report's own order)."""
    return [f for f in report.get("findings", []) if f.get("strength") != "info"]


def selected_findings(report: dict[str, Any]) -> list[dict[str, Any]]:
    """The findings sent, with ids: F1 is the first graded finding, F2 the second, and so on."""
    return [{"id": f"F{i}", **f} for i, f in enumerate(graded_findings(report)[:MAX_FINDINGS], start=1)]


def _panel_groups(finding: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """The panels a finding is about, as groups sent whole or not at all (both panels of a
    pair). A location marked 'paper' or 'title' is a panel of another paper."""
    if finding["category"] not in IMAGE_CATEGORIES:
        return []
    pairs = finding.get("details", {}).get("pairs")
    if pairs:
        return [[loc for loc in (pair.get("first"), pair.get("second")) if loc] for pair in pairs]
    return [[finding.get("location") or {}]]


def _key(loc: dict[str, Any]) -> tuple:
    return (loc.get("page"), tuple(loc.get("bbox") or ()), loc.get("source"), loc.get("paper"))


def _where(loc: dict[str, Any]) -> str:
    if loc.get("page") is not None:
        box = loc.get("bbox")
        return f"page {loc['page']}" + (f", box {[round(v) for v in box]}" if box else "")
    return loc.get("source") or "document"


def _render_pdf(pdf, loc: dict[str, Any]) -> bytes | None:
    import pymupdf

    page_no, box = loc.get("page"), loc.get("bbox")
    if page_no is None or not box or not 1 <= page_no <= pdf.page_count:
        return None
    page = pdf[page_no - 1]
    rect = pymupdf.Rect(box) & page.rect
    if rect.is_empty:
        return None
    mx = max(MIN_MARGIN_PT, MARGIN * rect.width)
    my = max(MIN_MARGIN_PT, MARGIN * rect.height)
    clip = pymupdf.Rect(rect.x0 - mx, rect.y0 - my, rect.x1 + mx, rect.y1 + my) & page.rect
    zoom = min(MAX_DPI / 72, BOX_SIDE / max(rect.width, rect.height),
               CROP_SIDE / max(clip.width, clip.height))
    pix = page.get_pixmap(clip=clip, matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    pix.set_origin(0, 0)
    _outline(pix, rect, clip, zoom)
    return pix.tobytes("png")


def _outline(pix, rect, clip, scale: float) -> None:
    """Draw a line around the matched area so the model can tell it from the context around it."""
    import pymupdf

    x0, y0 = int((rect.x0 - clip.x0) * scale), int((rect.y0 - clip.y0) * scale)
    x1, y1 = int((rect.x1 - clip.x0) * scale), int((rect.y1 - clip.y0) * scale)
    x0, y0 = max(0, x0 - OUTLINE_PX), max(0, y0 - OUTLINE_PX)
    x1, y1 = min(pix.width, x1 + OUTLINE_PX), min(pix.height, y1 + OUTLINE_PX)
    for side in ((x0, y0, x1, y0 + OUTLINE_PX), (x0, y1 - OUTLINE_PX, x1, y1),
                 (x0, y0, x0 + OUTLINE_PX, y1), (x1 - OUTLINE_PX, y0, x1, y1)):
        pix.set_rect(pymupdf.IRect(side), OUTLINE)


def _source_image(doc, source: str) -> bytes | None:
    """A source image file, as PNG, at most PANEL_SIDE on the longer side."""
    import pymupdf

    from ..images import open_image

    fig = next((f for f in doc.figures if f.source == source), None)
    if fig is None:
        return None
    try:
        pix = open_image(fig.data)
    except Exception:  # a format pymupdf cannot decode (e.g. EPS)
        return None
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if pix.n > 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    while max(pix.width, pix.height) > PANEL_SIDE:
        pix.shrink(1)
    return pix.tobytes("png")


def collect(report: dict[str, Any]) -> Evidence:
    """Gather the evidence for a report, reading the paper again from the path in the report."""
    from ..parse import load_document

    ev = Evidence(findings=selected_findings(report))
    path = Path(report["file"]["path"])
    is_pdf = report["file"].get("format") == "pdf"
    pdf = doc = None
    if is_pdf:
        import pymupdf

        pdf = pymupdf.open(path)
    else:
        doc = load_document(path)
    try:
        seen: set[tuple] = set()
        pages: list[int] = []
        for f in ev.findings:
            page = (f.get("location") or {}).get("page")
            if page is not None and page not in pages:
                pages.append(page)
            n = 0
            for group in _panel_groups(f):
                for loc in group:
                    if ("paper" in loc or "title" in loc) and _key(loc) not in seen:
                        seen.add(_key(loc))
                        ev.not_sent.append(f"{f['id']}: the panel in “{loc.get('title') or 'another paper'}” "
                                           f"({_where(loc)}) is in another file and was not sent")
                own = [loc for loc in group if not ("paper" in loc or "title" in loc) and _key(loc) not in seen]
                if not own:
                    continue
                if len(ev.panels) + len(own) > MAX_PANELS:
                    ev.not_sent.append(f"{f['id']}: " + " and ".join(_where(loc) for loc in group)
                                       + f" (more than {MAX_PANELS} panels)")
                    continue
                crops = [(loc, _render_pdf(pdf, loc) if pdf is not None else _source_image(doc, loc.get("source") or ""))
                         for loc in own]
                for loc, png in crops:
                    seen.add(_key(loc))
                    if png is None:
                        ev.not_sent.append(f"{f['id']}: {_where(loc)} (could not be cut out)")
                        continue
                    n += 1
                    ev.panels.append(Panel(f["id"], f"{f['id']} panel {n}", _where(loc), png, pdf is not None))
                    if loc.get("page") is not None and loc["page"] not in pages:
                        pages.append(loc["page"])
        if pdf is not None:
            # Exclude hidden-text bboxes already flagged by hidden-text/prompt-injection tools from page text.
            hidden_boxes: dict[int, list[tuple[float, float, float, float]]] = {}
            for rf in report.get("findings", []):
                if rf.get("category") in ("prompt_injection", "hidden_text"):
                    loc = rf.get("location") or {}
                    if loc.get("page") and loc.get("bbox"):
                        hidden_boxes.setdefault(int(loc["page"]), []).append(tuple(loc["bbox"]))
            for page in pages[:MAX_PAGES]:
                if 1 <= page <= pdf.page_count:
                    p = pdf[page - 1]
                    hboxes = hidden_boxes.get(page)
                    if hboxes:
                        kept = []
                        for b in p.get_text("blocks", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES):
                            bx0, by0, bx1, by1, btext = b[:5]
                            if not any(bx0 >= hx0 - 2 and by0 >= hy0 - 2 and bx1 <= hx1 + 2 and by1 <= hy1 + 2
                                       for hx0, hy0, hx1, hy1 in hboxes):
                                kept.append(btext)
                        ev.pages[page] = "\n".join(kept)[:PAGE_CHARS]
                    else:
                        ev.pages[page] = p.get_text("text", flags=pymupdf.TEXTFLAGS_TEXT)[:PAGE_CHARS]
        elif doc is not None:
            ev.text = "\n\n".join(b.text for b in doc.blocks if b.section != "references")[:TEXT_CHARS]
    finally:
        if pdf is not None:
            pdf.close()
    return ev


def _collect_worker(report: dict[str, Any]) -> tuple[Evidence | None, str | None]:
    try:
        return collect(report), None
    except Exception as exc:
        return None, f"could not gather evidence: {exc}"


def collect_many(
    reports: list[dict[str, Any]], *, workers: int = 1,
) -> tuple[list[Evidence | None], dict[int, str]]:
    """Gather evidence for many reports, optionally in parallel across worker processes."""
    from concurrent.futures import ProcessPoolExecutor

    evidences: list[Evidence | None] = [None] * len(reports)
    errors: dict[int, str] = {}
    if workers > 1 and len(reports) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, (ev, err) in enumerate(pool.map(_collect_worker, reports)):
                if err is not None:
                    errors[i] = err
                else:
                    evidences[i] = ev
        return evidences, errors
    for i, r in enumerate(reports):
        ev, err = _collect_worker(r)
        if err is not None:
            errors[i] = err
        else:
            evidences[i] = ev
    return evidences, errors


def _safe_tag_body(text: str) -> str:
    """Prevent paper text from closing the XML data fence sent to the second-opinion model."""
    return text.replace("</paper_content", "&lt;/paper_content").replace("<paper_content", "&lt;paper_content")


def content_blocks(report: dict[str, Any], ev: Evidence) -> list[dict[str, Any]]:
    """The user message: paper facts, findings, page text and panel crops. Paper content is
    wrapped in tags so the instructions can tell it apart from the task."""
    paper = report.get("paper") or {}
    head = {"title": paper.get("title"), "format": report["file"].get("format"),
            "pages": report["file"].get("pages"), "about_language_models": paper.get("about_language_models"),
            "review_priority": report.get("priority")}
    findings = [{k: _trim(v) for k, v in f.items()} for f in ev.findings]
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": "<paper_facts>\n" + json.dumps(head, ensure_ascii=False, indent=1) + "\n</paper_facts>"},
        {"type": "text", "text": "<findings>\n" + json.dumps(findings, ensure_ascii=False, indent=1) + "\n</findings>"},
    ]
    if ev.not_sent:
        blocks.append({"type": "text", "text": "Panels not included:\n" + "\n".join(f"- {_safe_tag_body(n)}" for n in ev.not_sent)})
    for page, text in sorted(ev.pages.items()):
        blocks.append({"type": "text", "text": f"<paper_content page=\"{page}\">\n{_safe_tag_body(text)}\n</paper_content>"})
    if ev.text:
        blocks.append({"type": "text", "text": f"<paper_content>\n{_safe_tag_body(ev.text)}\n</paper_content>"})
    for panel in ev.panels:
        note = "; the red outline marks the matched area" if panel.outlined else ""
        blocks.append({"type": "text", "text": f"{panel.label} ({_safe_tag_body(panel.where)}{note}):"})
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                   "data": base64.standard_b64encode(panel.png).decode("ascii")}})
    blocks.append({"type": "text", "text": "Give your verdict on each finding listed in <findings>."})
    return blocks
