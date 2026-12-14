# SPDX-License-Identifier: AGPL-3.0-or-later
"""Edited backgrounds in blots and images: straight steps inside the background.

A real blot or micrograph background changes gradually. Splicing lanes together, pasting a
patch over a region or painting the background leaves a sharp step in the background level
along a straight line: the "discontinuities" that become obvious when the levels are adjusted.
Each photographic panel is scanned for vertical and horizontal runs of such steps, away from
bands and other content. Edges of the panel itself and of drawn frames are not counted."""
from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from ..images import locate
from ..images.ops import box_blur3 as _smooth
from ..model import Document, Finding, Strength
from ..ruleset import Rules
from .duplication import _cached_drawn, _cached_panels, _colour_crop
from .imagemeta import figure_location

_cv2: Any
try:
    _cv2 = importlib.import_module("cv2")
    _cv2.setNumThreads(1)
except ImportError:
    _cv2 = None

NAME = "background_edit"
STEP = 3.0  # grey levels between the two sides of a step (after light smoothing)
MAX_STEP = 40.0  # larger steps are content edges (bands, cells), not background
MIN_RUN = 15  # pixels of steps along a line, at least
MARGIN = 6  # pixels left out along the panel's edges (frames, borders)
MAX_FINDINGS = 10
MIN_SIDE, MIN_AREA, MAX_ASPECT = 24, 3000, 16  # panels smaller or longer are left out


def _background_mask(s: np.ndarray) -> np.ndarray:
    """The background: near the panel's most common level (light blots, dark gels and
    fluorescence alike), not clipped, and away from content."""
    counts = np.bincount(np.clip(s, 0, 255).astype(int).ravel() // 4, minlength=64)
    level = float(np.argmax(counts) * 4 + 2)
    near = (np.abs(s - level) <= MAX_STEP) & (s > 3) & (s < 250)
    # away from bands and other content: shrink the background by 3 pixels
    m = near.copy()
    for _ in range(3):
        m[1:, :] &= m[:-1, :].copy()
        m[:-1, :] &= m[1:, :].copy()
        m[:, 1:] &= m[:, :-1].copy()
        m[:, :-1] &= m[:, 1:].copy()
    return m


SHARPNESS = 2.5  # change across the line against the change just beside it
MAX_OUTER_RATIO = 0.30  # immediate outer 1px same-sign slopes must not carry >=30% of the step (smooth lane ramp)
SMOOTH_BACKGROUND = 3.0  # grey levels: background texture of blots and gels (micrographs are rougher)
DRAWN_TEXTURE = 0.05  # below this the background has no noise at all: drawn, not imaged
STACKED = 0.9  # a horizontal line across this share of the width joins two stacked blots
SIDE = 3  # pixels averaged on each side of a candidate line
GAP = 1  # pixels between the line and each side
MIN_CROSSING = 0.7  # the background on both sides spans this share of the panel's height (or width) ...
MIN_STEPPED = 0.7  # ... and the change across the line has the same sign along this share of it


def panel_steps(panel: np.ndarray) -> list[tuple[str, int, int, int, float, int]]:
    """Straight step lines in a panel's background: (direction, position, start, end, share,
    sign of the step: +1 lighter after the line, -1 darker).
    A line counts when it crosses most of the panel through background and the background
    level differs between its two sides nearly all along it."""
    raw = panel.astype(np.float32)
    s = _smooth(raw)
    bg = _background_mask(s)
    if bg.sum() < 200:
        return []
    texture = float(np.median(np.abs(raw - s)[bg]))
    if texture > SMOOTH_BACKGROUND or texture < DRAWN_TEXTURE:
        return []  # textured micrographs and photos; noise-free drawings
    out = []
    for direction, img, mask in (("vertical", raw, bg), ("horizontal", raw.T, bg.T)):
        n_rows, n_cols = img.shape
        k = SIDE + GAP
        if n_cols < 2 * k + 2 * MARGIN + 1 or n_rows < MIN_RUN:
            continue
        m = np.cumsum(np.pad(mask.astype(np.int32), ((0, 0), (1, 0))), axis=1)
        xs = np.arange(k, n_cols - k)
        sides_bg = (
            ((m[:, xs] - m[:, xs - k]) == k)
            & ((m[:, xs + k + 1] - m[:, xs + 1]) == k)
        )
        rows = np.arange(n_rows)[:, None]
        sides_bg &= (rows >= MARGIN) & (rows < n_rows - MARGIN)
        crossing = sides_bg.sum(axis=0)
        usable = crossing >= max(MIN_RUN, MIN_CROSSING * n_rows)
        if not usable.any():
            continue
        u_mask = sides_bg[:, usable]
        u_xs = xs[usable]
        # Compute primary step/near/sustained checks first; only evaluate outer slopes & same_sign on survivors.
        across = np.where(u_mask, img[:, u_xs + 1] - img[:, u_xs - 1], np.nan)
        with np.errstate(all="ignore"):
            step = np.nanmedian(across, axis=0)
        sgn = np.sign(step)
        pre = (
            (np.abs(step) >= STEP)
            & (np.abs(step) <= MAX_STEP)
            & (u_xs >= MARGIN + k)
            & (u_xs < n_cols - MARGIN - k)
        )
        if not pre.any():
            continue
        p_mask = u_mask[:, pre]
        p_xs = u_xs[pre]
        p_step = step[pre]
        p_sgn = sgn[pre]
        beside = np.where(
            p_mask,
            np.maximum(np.abs(img[:, p_xs - 1] - img[:, p_xs - 3]), np.abs(img[:, p_xs + 3] - img[:, p_xs + 1])),
            np.nan,
        )
        left_side = (img[:, p_xs - 3] + img[:, p_xs - 2] + img[:, p_xs - 1]) / 3.0
        right_side = (img[:, p_xs + 1] + img[:, p_xs + 2] + img[:, p_xs + 3]) / 3.0
        sustained = np.where(p_mask, right_side - left_side, np.nan)
        outer_l = np.where(p_mask, img[:, p_xs - 1] - img[:, p_xs - 2], np.nan)
        outer_r = np.where(p_mask, img[:, p_xs + 2] - img[:, p_xs + 1], np.nan)
        with np.errstate(all="ignore"):
            near = np.nanmedian(beside, axis=0)
            sust = np.nanmedian(sustained, axis=0)
            ol = np.nanmedian(outer_l, axis=0)
            or_ = np.nanmedian(outer_r, axis=0)
        outer_same = np.maximum(0.0, p_sgn * ol) + np.maximum(0.0, p_sgn * or_)
        p_across = across[:, pre]
        agree = (np.sign(p_across) == p_sgn[None, :]) & p_mask
        cols = np.flatnonzero(usable)[pre]
        same_sign = agree.sum(axis=0) / crossing[cols]
        ok = (
            (np.abs(p_step) >= SHARPNESS * near)
            & (np.sign(sust) == p_sgn)
            & (np.abs(sust) >= STEP)
            & (outer_same <= MAX_OUTER_RATIO * np.abs(p_step))
            & (same_sign >= MIN_STEPPED)
        )
        for i in np.flatnonzero(ok):
            col = cols[i]
            ys = np.flatnonzero(sides_bg[:, col])
            share = float(crossing[col] / n_rows)
            usable_span = max(1, n_rows - 2 * MARGIN)
            if direction == "horizontal" and (ys[-1] + 1 - ys[0]) >= STACKED * usable_span:
                continue  # two blots stacked edge to edge: a layout join, not an edit
            out.append((direction, int(xs[col]), int(ys[0]), int(ys[-1]) + 1, share, int(p_sgn[i])))
    # neighbouring columns of one edge count once
    out.sort(key=lambda t: (t[0], t[1]))
    merged: list[tuple[str, int, int, int, float, int]] = []
    for t in out:
        if merged and merged[-1][0] == t[0] and t[1] - merged[-1][1] <= 2:
            if t[4] > merged[-1][4]:
                merged[-1] = t
            continue
        merged.append(t)
    # drop narrow opposite-sign stripe/rail pairs (e.g. 3-8px imaging chamber dividers or lines)
    keep: list[tuple[str, int, int, int, float, int]] = []
    idx = 0
    while idx < len(merged):
        if (
            idx + 1 < len(merged)
            and merged[idx][0] == merged[idx + 1][0]
            and merged[idx][5] == -merged[idx + 1][5]
            and merged[idx + 1][1] - merged[idx][1] <= 8
        ):
            idx += 2
            continue
        keep.append(merged[idx])
        idx += 1
    return keep


BAND_CONTRAST = 40  # grey levels a band differs from the background
BAND_SHAPE = 1.5  # bands are at least this much wider than high
BAND_FILL = 0.5  # and fill this much of their bounding box (blobs, not lines or letters)
BAND_HEIGHT = 4  # pixels, at least
BAND_GRID = 200  # the band search runs on a copy at most this wide


def _has_bands(panel: np.ndarray) -> bool:
    """Whether the panel looks like a blot or gel: at least one band on a smooth background.
    Plots with grid lines, heat maps, logos and lettering do not have band-shaped blobs."""
    s = _smooth(panel.astype(np.float32))
    step = max(1, int(np.ceil(max(s.shape) / BAND_GRID)))
    s = s[::step, ::step]
    level = float(np.argmax(np.bincount(np.clip(s, 0, 255).astype(int).ravel() // 4, minlength=64)) * 4 + 2)
    mask = np.abs(s - level) > BAND_CONTRAST
    mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = False  # frames drawn around panels
    min_height = max(1, BAND_HEIGHT // step)
    if _cv2 is not None:
        num_labels, _, stats, _ = _cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
        max_w = 0.98 * mask.shape[1]
        for lbl in range(1, num_labels):
            w = int(stats[lbl, _cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, _cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, _cv2.CC_STAT_AREA])
            if h >= min_height and w >= BAND_SHAPE * h and area >= BAND_FILL * h * w and w < max_w:
                return True
        return False
    seen = np.zeros_like(mask)
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        stack, cells = [(y, x)], []
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            cells.append((cy, cx))
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        ys, xs = zip(*cells)
        h, w = max(ys) - min(ys) + 1, max(xs) - min(xs) + 1
        if h >= min_height and w >= BAND_SHAPE * h and len(cells) >= BAND_FILL * h * w and w < 0.98 * mask.shape[1]:
            return True
    return False


def _is_colour_photo(fig, box) -> bool:
    """Multi-hue colour photographs or rainbow overlays (e.g. IVIS bioluminescence, histology)
    are not monochrome blots or gels."""
    if fig.color is None:
        return False
    c = _colour_crop(fig, box).reshape(-1, 3).astype(np.float32) / 255.0
    if c.size == 0:
        return False
    top, low = c.max(axis=1), c.min(axis=1)
    coloured = (top > 0.2) & (top - low > 0.3 * top)
    if float(coloured.mean()) < 0.01:
        return False
    r, g, b = c[coloured].T
    hue = (np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) + 360.0) % 360.0
    counts = np.bincount((hue // 30).astype(int) % 12, minlength=12) / coloured.sum()
    return int((counts >= 0.05).sum()) >= 2


def _is_heatmap_grid(panel: np.ndarray) -> bool:
    """A 2D matrix of tiled rectangular cells (e.g. gene-expression heatmap) has frequent sharp
    boundaries along BOTH columns and rows, unlike a blot or gel."""
    p = panel.astype(np.float32)
    if min(p.shape) < 32:
        return False
    col_edges = float((np.abs(np.diff(p, axis=1)).mean(axis=0) > 8.0).mean())
    row_edges = float((np.abs(np.diff(p, axis=0)).mean(axis=1) > 8.0).mean())
    return col_edges >= 0.05 and row_edges >= 0.05


def detect(doc: Document, rules: Rules, *, cache: dict | None = None) -> list[Finding]:
    figures = [f for f in doc.figures if f.gray is not None and len(f.pages) < 3]
    if not figures:
        return []
    # Locate first so `fig.gray` is already oriented as drawn before computing boxes and step axes.
    locate(figures)
    hits = []
    for fig in figures:
        if fig.hidden_placements and not fig.placements:
            continue
        for box in _cached_panels(fig, cache):
            x0, y0, x1, y1 = box
            arr = fig.gray[y0:y1, x0:x1]
            h, w = arr.shape
            if min(h, w) < MIN_SIDE or h * w < MIN_AREA or max(h, w) > MAX_ASPECT * min(h, w) or _cached_drawn(fig, box, arr, cache):
                continue
            if _is_colour_photo(fig, box) or _is_heatmap_grid(arr):
                continue
            lines = panel_steps(arr)
            if lines and _has_bands(arr):
                hits.append((fig, box, lines))
    if not hits:
        return []
    findings = []
    for fig, box, lines in hits:
        x0, y0 = box[0], box[1]
        parts = []
        for direction, pos, a, b, share, sign in lines:
            seg = (x0 + pos, y0 + a, x0 + pos + 1, y0 + b) if direction == "vertical" else (x0 + a, y0 + pos, x0 + b, y0 + pos + 1)
            parts.append((direction, seg, share, sign))
        # an area set apart on both sides: the background steps one way into it and back out
        bounded = any({sg for d2, _, _, sg in parts if d2 == d} == {1, -1} for d in ("vertical", "horizontal"))
        loc = figure_location(fig, box)
        text = ", ".join(f"{d} across {round(100 * sh)}% of the panel" for d, _, sh, _ in parts[:4])
        findings.append(Finding(
            detector=NAME, category="background_edit",
            strength=Strength.MODERATE if bounded else Strength.WEAK,
            title=("Background of a blot or image shows an area set apart by straight edges" if bounded
                   else "Background of a blot or image shows a straight discontinuity"),
            evidence=f"{loc.describe()}: {len(parts)} straight step{'s' if len(parts) > 1 else ''} in the background ({text})",
            location=loc,
            explanation=("The background level changes abruptly along a straight line, which a real blot or "
                         "micrograph background does not do. Lanes spliced together, a patch pasted over an area or "
                         "a painted background leave such lines. Spliced lanes are acceptable when the splice is "
                         "marked and declared. Look at the panel with the levels adjusted to the background."),
            details={"lines": [{"direction": d, "box": [int(v) for v in seg], "share": round(sh, 2),
                                "step": "lighter after" if sg > 0 else "darker after"} for d, seg, sh, sg in parts]},
        ))
    findings.sort(key=lambda f: f.strength != Strength.MODERATE)
    return findings[:MAX_FINDINGS]
