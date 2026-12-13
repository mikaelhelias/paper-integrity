# SPDX-License-Identifier: AGPL-3.0-or-later
"""Records shared by parsers, detectors and reports.

A parser turns a paper (PDF, LaTeX source or plain text) into a `Document`.
Detectors read a `Document` and return `Finding` records. Parsers record facts
(colour, size, paint order); detectors decide what those facts mean.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Strength(str, Enum):
    INFO = "info"
    WEAK = "weak"
    MODERATE = "moderate"
    STRONG = "strong"

    @property
    def rank(self) -> int:
        return _RANK[self]

    def weaker(self) -> "Strength":
        """One step weaker; INFO and WEAK stay where they are."""
        return {Strength.STRONG: Strength.MODERATE, Strength.MODERATE: Strength.WEAK}.get(self, self)

    def at_most(self, cap: "Strength") -> "Strength":
        return self if self.rank <= cap.rank else cap


_RANK = {Strength.INFO: 0, Strength.WEAK: 1, Strength.MODERATE: 2, Strength.STRONG: 3}

Rect = tuple[float, float, float, float]
RGB = tuple[float, float, float]


@dataclass
class Block:
    """A paragraph of readable text."""

    text: str
    page: int | None = None  # 1-based; None for sources without pages
    bbox: Rect | None = None
    section: str = "body"  # body | references | appendix
    source: str | None = None  # file:line for LaTeX and plain text
    lines: list[tuple[str, Rect]] = field(default_factory=list)  # PDF: each line with its box
    size: float | None = None  # PDF: largest font size in the block


@dataclass
class TextSpan:
    """Text with the facts needed to judge whether a reader can see it.

    Painted PDF text has the paint facts (colour, size, background, ...) and
    `hidden_by` None; the detector decides visibility. Text that the parser
    already knows is hidden (LaTeX hiding commands, hidden PDF layers,
    ActualText, annotations, metadata, embedded files) has `hidden_by` set
    to the reason(s), joined with "; ".
    """

    text: str
    page: int | None = None
    bbox: Rect | None = None
    seqno: int = 0
    size: float = 10.0
    color: RGB = (0.0, 0.0, 0.0)
    opacity: float = 1.0
    invisible: bool = False  # PDF text render mode 3
    on_page: bool = True
    background: str = "page"  # page | fill | image
    background_color: RGB | None = (1.0, 1.0, 1.0)
    rendered_color: RGB | None = None  # typical colour of the rendered page under the text
    covered_by: str | None = None  # image | fill
    clipped: bool = False  # painted outside the clipping area
    layer: str | None = None  # name of a switched-off layer holding the text
    source: str | None = None
    hidden_by: str | None = None
    soft: bool = False  # a channel where text is common: report only when it holds an instruction
    near_colored_background: bool = False  # LaTeX: a cell/box colour command is close by


@dataclass
class BibEntry:
    """A reference-list entry as written by the source (LaTeX .bbl / thebibliography).

    `fields` may hold structured parts when the source provides them:
    authors, title, year, doi, eprint (arXiv), url.
    """

    text: str
    source: str | None = None
    fields: dict[str, str] = field(default_factory=dict)


@dataclass
class Figure:
    """An image in the paper: an image drawn in a PDF, or an image file in a LaTeX source.

    `data` is the image file as stored (its metadata is read for provenance); for PDF
    images it is the embedded stream, which keeps the original file for JPEG and JPEG 2000.
    `gray` is a grey-level copy (a numpy array, at most `images.GRAY_SIDE` pixels on the
    longer side) for comparing images; None when the image could not be decoded.
    `color` is a small RGB copy (at most `images.COLOR_SIDE` pixels) of colour images.
    """

    data: bytes
    ext: str
    width: int
    height: int
    placements: list[tuple[int, Rect]] = field(default_factory=list)  # PDF: (page, box) where visibly drawn
    hidden_placements: list[tuple[int, Rect]] = field(default_factory=list)  # drawn but not visible (clipped, covered)
    source: str | None = None  # LaTeX: file name in the source
    gray: Any = None
    color: Any = None
    pages: list[int] = field(default_factory=list)  # PDF: pages that use the image
    ref: int | None = None  # PDF: object number of the image
    origin: Any = None  # PDF the image is in (path or bytes), for locating it on demand
    located: bool = False  # placements worked out (images.locate)
    mask_ref: int | None = None  # PDF: object number of the image's soft mask
    xmp: bytes = b""  # PDF: metadata record (XMP) attached to the image object, kept apart from `data`
    turn: Any = None  # PDF: how the image is drawn (matrix a, b, c, d) where it is first visible


@dataclass
class Comment:
    """A source comment (LaTeX `%` comment); not visible in the compiled paper."""

    text: str
    source: str


@dataclass
class DataSeries:
    """A numeric sequence extracted from a PDF vector plot, table, or spreadsheet."""

    values: list[float]
    kind: str  # vector_line | vector_line_x | vector_scatter_y | vector_scatter_x | vector_bar | spreadsheet_col | spreadsheet_row
    page: int | None = None
    bbox: Rect | None = None
    source: str | None = None
    paired: list[float] | None = None  # companion axis for 2D plots (used for jitter filtering & 2D matching)
    jitter_likely: bool = False  # True when a scatter X axis looks like narrow categorical strip-plot jitter


@dataclass
class Document:
    path: str
    format: str  # pdf | latex | jats | docx | spreadsheet | text
    title: str | None = None
    abstract: str | None = None
    llm_topic: bool = False  # the paper itself is about language models / chatbots
    page_count: int | None = None
    blocks: list[Block] = field(default_factory=list)
    spans: list[TextSpan] = field(default_factory=list)
    comments: list[Comment] = field(default_factory=list)
    bib_entries: list[BibEntry] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)
    series: list[DataSeries] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# formats whose figures are separate image files, named by `Location.source`
IMAGE_FILE_FORMATS = ("latex", "docx", "webpage", "image")


@dataclass
class Location:
    page: int | None = None
    bbox: Rect | None = None
    section: str | None = None
    source: str | None = None
    figure: str | None = None  # the figure's own label from its caption, e.g. "Figure 3"

    def describe(self) -> str:
        parts = []
        if self.figure:
            parts.append(self.figure)
        if self.page is not None:
            parts.append(f"page {self.page}")
        if self.source:
            parts.append(self.source)
        if self.section and self.section != "body" and not (self.figure and self.section == "figure"):
            parts.append(self.section)
        return ", ".join(parts) or "document"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.page is not None:
            out["page"] = self.page
        if self.bbox is not None:
            out["bbox"] = [round(v, 1) for v in self.bbox]
        if self.section:
            out["section"] = self.section
        if self.source:
            out["source"] = self.source
        if self.figure:
            out["figure"] = self.figure
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Location":
        bbox = d.get("bbox")
        return cls(d.get("page"), tuple(bbox) if bbox else None, d.get("section"), d.get("source"), d.get("figure"))


@dataclass
class Finding:
    detector: str
    category: str
    strength: Strength
    title: str
    evidence: str
    location: Location = field(default_factory=Location)
    explanation: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    tool: str | None = None  # the tool that found it (integrity.tools)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "detector": self.detector,
            "category": self.category,
            "strength": self.strength.value,
            "title": self.title,
            "evidence": self.evidence,
            "location": self.location.to_dict(),
            "explanation": self.explanation,
            "details": self.details,
        }
        if self.tool:
            out["tool"] = self.tool
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Finding":
        return cls(d["detector"], d["category"], Strength(d["strength"]), d["title"], d.get("evidence", ""),
                   Location.from_dict(d.get("location") or {}), d.get("explanation", ""), d.get("details") or {},
                   d.get("tool"))
