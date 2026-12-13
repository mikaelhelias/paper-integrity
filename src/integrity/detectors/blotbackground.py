# SPDX-License-Identifier: AGPL-3.0-or-later
"""Painted and cloned backgrounds inside a single blot image.

A scanned or photographed membrane has grain everywhere. Two traces of retouching are looked for:
patches with no grain at all beside background that has it (an area painted in one tone), and
areas of background whose grain is repeated elsewhere in the same image (copied over something).
Both are visible to the eye once the levels are narrowed around the membrane's own tone.

Meant for single images as vendors and posters show them. Figures in published PDFs are recompressed
by the publisher, which leaves noise-free blocks in clean backgrounds too."""
from __future__ import annotations

from typing import Any

from ..images import membrane
from ..model import Document, Finding, Strength
from ..ruleset import Rules
from .imagemeta import figure_location

NAME = "blot_background"
PAINTED, CLONED = "blot_background_painted", "blot_background_cloned"
FLAT_SHARE = 0.05  # of the background without grain ...
GRAINY_SHARE = 0.05  # ... beside at least this much background with grain ...
CLEAR_GRAIN = 1.0  # ... of this many grey levels: weak
STRONG_GRAIN = 1.4  # ... this many: moderate
LIGHTER = 0.1  # ... some of it lighter than the membrane's tone: an image clipped at its lightest tone is flat there
WHITE = 246  # a background this light is clipped as well
BANDS = 0.01  # of the membrane: without any band it is more likely a bar or panel of a chart
ABRUPT = 0.6  # ... that reaches up to the patches: share of their border zone with clear grain
SOLID = 0.75  # ... and is solid: flat gaps between the block edges of a compressed image are narrow
CLONED_TILES = 10  # neighbouring tiles repeated at one distance; a few alike also come from marks and compression
MAX_MEMBRANES = 4  # per image
MAX_FINDINGS = 20


def _details(fig: Any, m: membrane.Membrane, boxes: list, **more: Any) -> dict[str, Any]:
    h, w = fig.gray.shape
    return {"source": fig.source, "size": [w, h], "level": round(m.level), "membrane": list(m.box),
            "boxes": [list(b) for b in boxes], **more}


def detect(doc: Document, rules: Rules) -> list[Finding]:
    if not membrane.AVAILABLE:
        return []
    findings: list[Finding] = []
    for fig in doc.figures:
        if fig.gray is None or len(findings) >= MAX_FINDINGS or not membrane.may_be_blot(doc, fig):
            continue
        painted: tuple | None = None
        cloned: tuple | None = None
        for m in membrane.membranes(fig.gray)[:MAX_MEMBRANES]:
            flat = membrane.flat_patches(m)
            if flat.share >= FLAT_SHARE and flat.rest >= GRAINY_SHARE and flat.grain >= CLEAR_GRAIN \
                    and flat.border >= ABRUPT and flat.solid >= SOLID and flat.lighter >= LIGHTER and m.level < WHITE \
                    and m.background.mean() <= 1 - BANDS and (painted is None or flat.grain > painted[0].grain):
                painted = (flat, m)
            copy = membrane.cloned_background(m)
            if copy is not None and copy.tiles >= CLONED_TILES and (cloned is None or copy.tiles > cloned[0].tiles):
                cloned = (copy, m)
        if painted is not None:
            flat, m = painted
            findings.append(Finding(
                detector=NAME, category=PAINTED, strength=Strength.MODERATE if flat.grain >= STRONG_GRAIN else Strength.WEAK,
                title="Patches without any grain in a blot's background",
                evidence=(f"{flat.share * 100:.0f}% of the background has no noise at all; the rest has a grain of "
                          f"{flat.grain:.1f} grey levels, right up to the patches"),
                location=figure_location(fig, m.box),
                explanation=("A membrane's background has grain everywhere. Patches of one exact tone beside grainy "
                             "background look like areas painted over, for example to remove further bands. Raise the "
                             "contrast around the membrane's tone and look at the outline of the patches. Strong JPEG "
                             "compression of a very clean background can also flatten it, usually in square blocks."),
                details=_details(fig, m, flat.boxes, flat_share=round(flat.share, 3), grain=round(flat.grain, 2),
                                 border=round(flat.border, 2))))
        if cloned is not None:
            copy, m = cloned
            findings.append(Finding(
                detector=NAME, category=CLONED,
                strength=Strength.MODERATE,
                title="Background noise of a blot repeated within the image",
                evidence=f"{copy.tiles} neighbouring areas repeated at one distance, similarity {copy.similarity:.2f}",
                location=figure_location(fig, m.box),
                explanation=("The grain of a background is random, so the same grain twice in one image means an area "
                             "was copied, often to cover something. Raise the contrast and compare the two marked "
                             "areas. Regular patterns (a screen raster, membrane weave, scan lines) also repeat."),
                details=_details(fig, m, [copy.first, copy.second], tiles=copy.tiles, similarity=round(copy.similarity, 3))))
    return findings
