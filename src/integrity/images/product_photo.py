# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pictures on a company's page that are not data: photographs of the product itself.

Bottles, vials and boxes are photographed (or rendered) on one studio background, so every two of
them share their background and often the container too. They are recognised by three things that
blots, gels and micrographs do not have together: a smooth background whose tone changes slowly
over the picture, one object standing in it with next to nothing written beside it, and a light
label on that object."""
from __future__ import annotations

import importlib
from typing import Any

import numpy as np

_cv2: Any
try:
    _cv2 = importlib.import_module("cv2")
    _cv2.setNumThreads(1)
except ImportError:
    _cv2 = None

SIDE = 300  # pixels: longer side of the copy that is looked at
PADDING = 253  # lighter than this is the page added around a photograph
CALM = 1.5  # grey levels per pixel: the background changes more slowly than this
BACKGROUND = 0.45  # share of the picture, at least
TONE = 150  # grey level of the background, at least
SHADING = 22.0  # grey levels between its lightest and darkest parts: paper and membranes stay below
OBJECT, TALL = 0.08, 0.35  # the object's share of the picture, and of its height
BESIDE, BESIDE_COUNT = 0.35, 6  # other things in the picture: their area against the object's, their number
LABEL, LABEL_TONE = 0.04, 215  # share of the object covered by its largest light area, and how light


def is_product_photo(gray: np.ndarray | None) -> bool:
    """Whether a picture shows a labelled container on a studio background."""
    if _cv2 is None or gray is None:
        return False
    scale = SIDE / max(gray.shape)
    g = _cv2.resize(gray, None, fx=scale, fy=scale, interpolation=_cv2.INTER_AREA) if scale < 1 else gray
    rows = np.flatnonzero((g < PADDING).mean(axis=1) > 0.02)
    cols = np.flatnonzero((g < PADDING).mean(axis=0) > 0.02)
    if len(rows) < 60 or len(cols) < 60:
        return False
    g = np.ascontiguousarray(g[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1])
    h, w = g.shape
    soft = _cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
    slope = np.hypot(_cv2.Sobel(soft, _cv2.CV_32F, 1, 0), _cv2.Sobel(soft, _cv2.CV_32F, 0, 1)) / 8
    _, areas = _cv2.connectedComponents((slope < CALM).astype(np.uint8), connectivity=4)
    border = np.concatenate([areas[2], areas[:, 2], areas[:, -3]])  # not the bottom: the object may stand on it
    border = border[border > 0]
    if not len(border):
        return False
    background = areas == int(np.argmax(np.bincount(border)))
    if background.mean() < BACKGROUND:
        return False
    tones = soft[background]
    if np.median(tones) < TONE or np.percentile(tones, 97) - np.percentile(tones, 3) < SHADING:
        return False
    rest = _cv2.morphologyEx((~background).astype(np.uint8), _cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, parts, stats, _ = _cv2.connectedComponentsWithStats(rest)
    if n < 2:
        return False
    order = 1 + np.argsort(-stats[1:, 4])
    area, beside = int(stats[order[0], 4]), stats[order[1:], 4]
    if area < OBJECT * h * w or stats[order[0], 3] < TALL * h:
        return False
    if beside.sum() > BESIDE * area or int((beside > 12).sum()) > BESIDE_COUNT:
        return False
    outline, _ = _cv2.findContours((parts == order[0]).astype(np.uint8), _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_NONE)
    solid = np.zeros((h, w), np.uint8)
    _cv2.drawContours(solid, outline, -1, 1, -1)
    inside = _cv2.erode(solid, np.ones((5, 5), np.uint8)) > 0
    n, _, stats, _ = _cv2.connectedComponentsWithStats(((soft > LABEL_TONE) & inside).astype(np.uint8))
    return n > 1 and int(stats[1:, 4].max()) >= LABEL * max(1, int(inside.sum()))
