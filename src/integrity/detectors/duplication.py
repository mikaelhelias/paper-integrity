# SPDX-License-Identifier: AGPL-3.0-or-later
"""Duplicated image panels within a paper, also when rotated, mirrored or rescaled.

Each image is cut into panels along background gaps. Panels with photographic content
(blots, micrographs, photos, dense heat maps) are compared by a perceptual hash in all
eight orientations; candidate pairs are confirmed by correlation of the aligned panels.
With OpenCV installed, keypoint matching also finds panels that share only part of an
image (a crop, a zoomed view, an overlapping field), confirmed by correlation over the
shared area, and blot strips (rows of bands) are compared on fine detail at full
resolution (`images.strips`), which tells a reused strip from a look-alike one. With the
learned-feature model installed (`images.embeddings`), each panel's most similar panels by
learned features are also matched pair by pair (`keypoints.verify_pair`): recropped, zoomed,
recoloured or partly overlapping copies that the other comparisons miss. Line charts,
diagrams and other sparse panels are left out: identical axes and legends are normal.
Every match is then checked on fine detail, tile by tile across the shared area: fields of
evenly spread cells, blurred blots and scratch assays look alike as a whole but not in
detail. A channel shown next to the merged view of the same field (one colour channel
agrees, another does not) is left out too."""
from __future__ import annotations

import dataclasses
import re

import numpy as np

from ..images import captions as figure_captions
from ..images import embeddings, full_gray, full_grays, keypoints, locate, panel_types, resize, sharedparts, strips
from ..images.ops import TRANSFORMS as _TRANSFORMS
from ..images.ops import correlation as _correlation
from ..images.ops import phash as _phash
from ..images.ops import segments as _segments
from ..images.ops import variants as _variants
from ..model import Document, Finding, Location, Strength
from ..ruleset import Rules
from .imagemeta import figure_location

NAME = "image_duplication"
MAX_PANELS = 400
MAX_FINDINGS = 20
HASH_DISTANCE = 10  # of 63 bits
MIN_CORRELATION = 0.9
OVERLAP_CORRELATION = 0.7  # over the area two panels share, after keypoint alignment
NEAR_CORRELATION = 0.5  # from here on, a slightly stretched copy is tried as well


def _background(gray: np.ndarray) -> int:
    """The figure's background grey: the border's most common level, or white (the page)
    when no level dominates the border, as when the images reach the figure's edge."""
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]]).astype(np.int32)
    counts = np.bincount(border // 8, minlength=32)
    if np.max(counts) < 0.5 * border.size:
        return 255
    return int(np.argmax(counts) * 8 + 4)


def _panels(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes (x0, y0, x1, y1) of the panels, cut recursively along background rows and columns.
    White lines also separate panels when the images reach the figure's edge."""
    bg = _background(gray)
    is_bg = (np.abs(gray.astype(np.int16) - bg) <= 16) | (gray >= 240)
    out: list[tuple[int, int, int, int]] = []

    def cut(x0, y0, x1, y1, depth):
        sub = is_bg[y0:y1, x0:x1]
        rows = sub.mean(axis=1) >= 0.985
        cols = sub.mean(axis=0) >= 0.985
        if rows.all() or cols.all():
            return
        r = np.flatnonzero(~rows)
        c = np.flatnonzero(~cols)
        y0, y1, x0, x1 = y0 + r[0], y0 + r[-1] + 1, x0 + c[0], x0 + c[-1] + 1
        rows, cols = rows[r[0] : r[-1] + 1], cols[c[0] : c[-1] + 1]
        if depth < 6:
            for axis, gaps, _size in ((0, rows, y1 - y0), (1, cols, x1 - x0)):
                segments = _segments(gaps, 2)  # blot strips are often separated by thin white lines
                if len(segments) > 1:
                    for a, b in segments:
                        if axis == 0:
                            cut(x0, y0 + a, x1, y0 + b, depth + 1)
                        else:
                            cut(x0 + a, y0, x0 + b, y1, depth + 1)
                    return
        out.append((x0, y0, x1, y1))

    cut(0, 0, gray.shape[1], gray.shape[0], 0)
    return out


def _photographic(panel: np.ndarray, bg: int) -> bool:
    h, w = panel.shape
    if min(h, w) < 24 or h * w < 3000 or max(h, w) > 12 * min(h, w):  # blot strips are wide and low
        return False
    content = np.abs(panel.astype(np.int16) - bg) > 16
    if content.mean() < 0.4 or panel.std() < 10:
        return False
    hist = np.bincount(panel.flatten() // 8, minlength=32) / panel.size
    entropy = -np.sum(hist[hist > 0] * np.log2(hist[hist > 0]))
    return entropy >= 2.5  # blots: light background with a few dark bands; flat-colour diagrams fall below


FLAT_LINE = 1.5  # grey levels of median deviation along a row or column of a scale bar
FLAT_LINES = 0.95  # share of rows (or columns) that are flat


def _scale_bar(p: np.ndarray) -> bool:
    """A colour-scale bar or gradient: flat along one direction, apart from its edges and a few
    tick marks. Measured on the central part; blots have band rows and do not qualify."""
    h, w = p.shape
    core = p[int(0.1 * h):int(0.9 * h) + 1, int(0.1 * w):int(0.9 * w) + 1]
    if core.size < 100 or core.std() < 5:
        return False
    for lines in (core, core.T):
        dev = np.median(np.abs(lines - np.median(lines, axis=1, keepdims=True)), axis=1)
        if float((dev <= FLAT_LINE).mean()) >= FLAT_LINES:
            return True
    return False


def _floating_graphic(p: np.ndarray, gmag: np.ndarray) -> bool:
    """An isolated schematic icon or 3D molecular render (e.g. BioRender, PyMOL) floating on a
    noise-free pure-white digital canvas rather than filling a rectangular camera/membrane frame."""
    h, w = p.shape
    if h < 20 or w < 20:
        return False
    border = np.concatenate([p[0], p[-1], p[:, 0], p[:, -1]])
    bmode = float(np.median(border))
    if bmode < 250.0 or float((border >= 245.0).mean()) < 0.65:
        return False
    if float((p >= 245.0).mean()) < 0.18:
        return False
    flat_bg = float(((np.abs(p - bmode) <= 4.0) & (gmag < 1.5)).mean())
    if flat_bg < 0.08:
        return False
    ch, cw = max(4, h // 10), max(4, w // 10)
    corners = (p[:ch, :cw], p[:ch, -cw:], p[-ch:, :cw], p[-ch:, -cw:])
    flat_corners = sum(abs(float(np.median(c)) - bmode) <= 5.0 and float(np.std(c)) <= 3.0 for c in corners)
    return flat_corners >= 2


def _text_only(p: np.ndarray, gmag: np.ndarray) -> bool:
    """Text-only banners, column headers, or rasterized labels (even with wide spaces between
    words): uniform white/black background where foreground ink consists of thin crisp strokes
    rather than smooth blobs or bands."""
    border = np.concatenate([p[0], p[-1], p[:, 0], p[:, -1]])
    bmode = float(np.median(border))
    if not (bmode >= 225.0 or bmode <= 30.0):
        return False
    bg_share = float((np.abs(p - bmode) <= 15.0).mean())
    if bg_share < 0.60:
        return False
    fg = np.abs(p - bmode) > 25.0
    fg_share = float(fg.mean())
    if not 0.005 <= fg_share <= 0.35:
        return False
    fg_sum = max(1, int(fg.sum()))
    stroke_edge = float(((gmag > 25.0) & fg).sum() / fg_sum)
    smooth_blob = float(((gmag < 15.0) & fg).sum() / fg_sum)
    return stroke_edge >= 0.65 and smooth_blob < 0.25


def _is_colorbar(p: np.ndarray) -> bool:
    """Narrow vertical legend/colorbar strip (e.g. IVIS radiance or heatmap colour scale),
    even with tick numbers alongside one edge: a contiguous vertical stripe is nearly
    constant horizontally while sweeping smoothly across a broad intensity range vertically."""
    h, w = p.shape
    if w < 6 or h / max(1, w) < 3.5:
        return False
    stripe = max(3, int(round(0.28 * w)))
    step = max(1, stripe // 2)
    for x0 in range(0, w - stripe + 1, step):
        core = p[:, x0 : x0 + stripe]
        short_std = float(np.median(core.std(axis=1)))
        long_profile = core.mean(axis=1)
        long_range = float(np.percentile(long_profile, 95) - np.percentile(long_profile, 5))
        smooth_step = float(np.percentile(np.abs(np.diff(long_profile)), 90))
        if short_std < 6.0 and long_range >= 40.0 and smooth_step < 6.0:
            return True
    return False


def _is_colour_key(p: np.ndarray) -> bool:
    """Colour key of a plot or heat map, upright or lying: every line across its middle is one
    grey level, while the level changes along it, either in even steps or smoothly. Ticks and a
    frame stay outside the part that is measured; blot lanes fail on noise or on band edges."""
    for q in (p, p.T):
        h, w = q.shape
        if w < 6 or h < 2.5 * w:
            continue
        end = max(2, int(0.06 * h))
        core = q[end : h - end, int(0.35 * w) : max(int(0.35 * w) + 3, int(0.65 * w))]
        profile = np.median(core, axis=1)
        if float(np.percentile(profile, 95) - np.percentile(profile, 5)) < 40.0:
            continue
        across = core.std(axis=1)
        change = np.abs(np.diff(profile))
        if float((across <= 4.0).mean()) >= 0.9:
            steps = [(a + b) / 2 for a, b in _segments(change < 2.5, 1)]
            gaps = np.diff(steps)
            if len(steps) >= 8 and (gap := float(np.median(gaps))) >= 2.5:
                if float((np.abs(gaps - gap) <= 0.25 * gap + 0.5).mean()) >= 0.5:
                    return True
        if float((across <= 2.0).mean()) >= 0.95 and float(change.max()) <= 12.0:
            return True
    return False


def _is_ruler_strip(p: np.ndarray) -> bool:
    """Physical cm/mm ruler strip (periodic narrow vertical tick marks along a light/grey bar)."""
    h, w = p.shape
    if w < 48 or h < 18 or float(np.median(p)) < 100.0:
        return False
    for band in (p[: max(6, int(0.42 * h)), :], p[min(h - 6, int(0.58 * h)) :, :]):
        prof = band.mean(axis=0)
        base = float(np.percentile(prof, 80))
        if base < 110.0:
            continue
        dark = prof < base - 18.0
        runs = _segments(~dark, 1)
        ticks = [(a, b) for a, b in runs if 1 <= (b - a) <= max(4, w // 35)]
        if len(ticks) < 6:
            continue
        centers = np.array([(a + b) * 0.5 for a, b in ticks], dtype=np.float32)
        gaps = np.diff(centers)
        med = float(np.median(gaps))
        if med < 3.0:
            continue
        close = np.abs(gaps - med) <= max(1.5, 0.16 * med)
        if float(close.mean()) >= 0.70:
            return True
    return False


def _drawn(panel: np.ndarray) -> bool:
    """Lettering, bar charts and other drawn graphics that pass as photographic: dense sharp
    edges with few mid-tones, evenly filled areas, text-only headers, shaded vector clipart, or
    3D renders on white."""
    p = panel.astype(np.float32)
    if _scale_bar(p) or _is_colorbar(p) or _is_colour_key(p) or _is_ruler_strip(p):
        return True
    gy, gx = strips._fast_gradient(p)
    gmag = np.hypot(gx, gy)
    edges = float((gmag > 40).mean())
    if edges > 0.25 and float(((p > 50) & (p < 205)).mean()) < 0.4:
        return True  # text
    if _text_only(p, gmag):
        return True
    inner = (p > 10) & (p < 245)
    inner_sum = max(1, int(inner.sum()))
    share = float(inner.mean())
    flat = float(((np.abs(gx) < 0.5) & (np.abs(gy) < 0.5) & inner).sum() / inner_sum)
    if flat > 0.3 or (share < 0.6 and edges > 0.1):  # filled bars; axes and labels on white
        return True
    if _floating_graphic(p, gmag):
        return True
    # Shaded vector clipart (e.g. BioRender icons) floating on white: mostly bright white
    # canvas around smooth-filled shapes bounded by crisp outlines.
    smooth_fill = float(((np.abs(gx) < 1.0) & (np.abs(gy) < 1.0) & inner).sum() / inner_sum)
    return float((p >= 225).mean()) >= 0.50 and smooth_fill >= 0.06 and float((gmag > 25).mean()) >= 0.06


SINGLE_BAND_WIDTH = 45  # points on the page


def _single_band(panel: np.ndarray, fig, box) -> bool:
    """One blot band cut out on its own (bands separated by white space): a single smooth dark
    blob on a light background. Bands look alike and are nearly symmetric, so a match between
    two of them means little. Decided only once the image's size on the page is known."""
    if not fig.placements:
        return False
    p = panel.astype(np.float32)
    light = float(np.percentile(p, 90))
    if light < 150:
        return False
    dark = p < light - 40
    if len(_segments(dark.mean(axis=0) <= 0.1, 2)) != 1 or len(_segments(dark.mean(axis=1) <= 0.1, 2)) != 1:
        return False
    gy, gx = strips._fast_gradient(p)
    if float((np.hypot(gx, gy) > 40).mean()) >= 0.01:
        return False
    page_box = fig.placements[0][1]
    width = (box[2] - box[0]) * (page_box[2] - page_box[0]) / fig.gray.shape[1]
    return width < SINGLE_BAND_WIDTH


HUE_BINS = 12
MIN_FAMILY = 0.1  # share of the coloured pixels a hue family needs
MIN_COLOURED = 0.05  # share of pixels that must be coloured for a panel to have hues at all
FLUOR_DARK_MEDIAN = 60.0  # dark-background fluorescence channels sit well below this grey median
FLUOR_HUE_DIFF = 25.0  # degrees apart for two single-hue fluorescence channels of the same field


def _hue_families(fig, box) -> set[int] | None:
    """Hue bins (30 degrees wide) that hold a sizeable share of the panel's coloured pixels;
    adjacent bins form one family, kept as their first bin. None for grey images."""
    if fig.color is None:
        return None
    c = _colour_crop(fig, box).reshape(-1, 3).astype(np.float32) / 255
    top, low = c.max(axis=1), c.min(axis=1)
    coloured = (top > 0.2) & (top - low > 0.3 * top)
    if coloured.mean() < MIN_COLOURED:
        return set()
    r, g, b = c[coloured].T
    hue = (np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) + 360) % 360
    counts = np.bincount((hue // (360 / HUE_BINS)).astype(int) % HUE_BINS, minlength=HUE_BINS) / coloured.sum()
    big = counts >= MIN_FAMILY
    return {k for k in range(HUE_BINS) if big[k] and not big[(k - 1) % HUE_BINS]} or {int(np.argmax(counts))}


def _mean_hue_deg(fig, box) -> float | None:
    """Circular mean hue in [0, 360) of the coloured pixels in a panel, or None if grey."""
    if fig.color is None:
        return None
    c = _colour_crop(fig, box).reshape(-1, 3).astype(np.float32) / 255
    top, low = c.max(axis=1), c.min(axis=1)
    coloured = (top > 0.2) & (top - low > 0.3 * top)
    if coloured.mean() < MIN_COLOURED:
        return None
    r, g, b = c[coloured].T
    ang = np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)
    return float((np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) + 360) % 360)


def _same_figure_or_page(fa, fb) -> bool:
    if fa is fb:
        return True
    if fa.origin is fb.origin and fa.placements and fb.placements:
        return fa.placements[0][0] == fb.placements[0][0]
    return bool(fa.origin is fb.origin and fa.pages and fb.pages and fa.pages[0] == fb.pages[0])


def _different_channels(pa, pb, ha: set[int] | None, hb: set[int] | None) -> bool:
    """Two single-hue fluorescence channels of the same tissue field shown in different colours
    within the same figure/page (e.g. DAPI blue vs GFP green vs RFP red in multiplex IF)."""
    (fa, ba, a), (fb, bb, b) = pa, pb
    if ha is None or hb is None or len(ha) != 1 or len(hb) != 1:
        return False
    if not _same_figure_or_page(fa, fb):
        return False
    if float(np.median(a)) >= FLUOR_DARK_MEDIAN or float(np.median(b)) >= FLUOR_DARK_MEDIAN:
        return False
    da, db = _mean_hue_deg(fa, ba), _mean_hue_deg(fb, bb)
    if da is None or db is None:
        return False
    diff = min((da - db) % 360.0, (db - da) % 360.0)
    return diff >= FLUOR_HUE_DIFF


def _merged_view(pa, pb) -> bool:
    """One panel shows a single channel and the other the overlay that contains it (the same
    field shown as one channel, then merged with others), or two separate single-hue fluorescence
    channels of the same field. Stains such as H&E show several hues in both panels and do not qualify."""
    (fa, ba, _), (fb, bb, _) = pa, pb
    ha, hb = _hue_families(fa, ba), _hue_families(fb, bb)
    if ha is None and hb is None:
        return False
    if _different_channels(pa, pb, ha, hb):
        return True
    for single, merged in ((ha, hb), (hb, ha)):
        if merged is None or len(merged) < 2:
            continue
        if single is None or not single:  # a grey channel next to a coloured overlay
            return True
        if len(single) == 1 and _near(single, merged):
            return True
    return ha is not None and hb is not None and _added_channel(_rgb(fa, ba), _rgb(fb, bb))


RGB_SIDE = 48
ADDED_SPREAD = 15  # grey levels of variation an added channel gains over the single view ...
ADDED_RATIO = 1.8  # ... and at least this many times its variation there
SAME_CHANNEL = 0.8  # correlation of the single view's own colour with the merged view's


def _colour_crop(fig, box) -> np.ndarray:
    """The panel in the colour copy, kept one pixel inside its edges: the copy is smaller
    than the grey one, and edge pixels would mix in the background around the panel."""
    sy, sx = fig.color.shape[0] / fig.gray.shape[0], fig.color.shape[1] / fig.gray.shape[1]
    y0, y1 = int(np.ceil(box[1] * sy)) + 1, int(box[3] * sy) - 1
    x0, x1 = int(np.ceil(box[0] * sx)) + 1, int(box[2] * sx) - 1
    if y1 <= y0 or x1 <= x0:
        y0, y1, x0, x1 = int(box[1] * sy), int(box[1] * sy) + 1, int(box[0] * sx), int(box[0] * sx) + 1
    return fig.color[y0:y1, x0:x1]


def _rgb(fig, box) -> np.ndarray:
    c = _colour_crop(fig, box).astype(np.float32)
    return np.stack([resize(c[:, :, k], RGB_SIDE, RGB_SIDE).ravel() for k in range(3)], axis=1)


def _added_channel(xa: np.ndarray, xb: np.ndarray) -> bool:
    """The merged view repeats the single view's colour channel and adds one it lacks (a
    nuclear stain, say), where the single view's own colour is the same in both."""
    keep = (xa.min(axis=1) <= 150) & (xb.min(axis=1) <= 150)  # leave out white labels and scale bars
    if keep.mean() < 0.5:
        return False
    xa, xb = xa[keep], xb[keep]
    for single, merged in ((xa, xb), (xb, xa)):
        spread_s, spread_m = single.std(axis=0), merged.std(axis=0)
        own = int(np.argmax(spread_s))
        if _correlation(single[:, own], merged[:, own]) < SAME_CHANNEL:
            continue
        if any(spread_m[c] - spread_s[c] >= ADDED_SPREAD and spread_m[c] >= ADDED_RATIO * spread_s[c]
               for c in range(3) if c != own):
            return True
    return False


def _near(single: set[int], merged: set[int]) -> bool:
    k = next(iter(single))
    return any(min((k - m) % HUE_BINS, (m - k) % HUE_BINS) <= 1 for m in merged)


SELF_TURN = 0.7  # a panel this alike to itself turned does not show which way a copy was turned
STRIP_PANEL_DETAIL = 0.72  # locally-normalized fine-detail bar for horizontal single-row blot strips


def _strip_frame(arr: np.ndarray) -> np.ndarray:
    """Peel dark drawn rectangular borders (e.g. box frames around Western blots) from a
    light-background panel so frames do not inflate similarity or symmetry checks."""
    h, w = arr.shape
    if h < 20 or w < 20:
        return arr
    med = float(np.median(arr))
    if med < 100:
        return arr
    y0, y1, x0, x1 = 0, h, 0, w
    max_t = min(8, h // 6, w // 6)
    while y0 < max_t and float(np.percentile(arr[y0], 75)) < med - 25:
        y0 += 1
    while h - y1 < max_t and float(np.percentile(arr[y1 - 1], 75)) < med - 25:
        y1 -= 1
    while x0 < max_t and float(np.percentile(arr[:, x0], 75)) < med - 25:
        x0 += 1
    while w - x1 < max_t and float(np.percentile(arr[:, x1 - 1], 75)) < med - 25:
        x1 -= 1
    if y0 > 0:
        y0 += 1
    if y1 < h:
        y1 -= 1
    if x0 > 0:
        x0 += 1
    if x1 < w:
        x1 -= 1
    if y1 - y0 < 12 or x1 - x0 < 12:
        return arr
    return arr[y0:y1, x0:x1]


def _turn_established(b: np.ndarray, k: int) -> bool:
    if not k:
        return False
    sb = _strip_frame(b)
    vb = _variants(sb)[k]
    if _correlation(resize(sb, 64, 64), resize(vb, 64, 64)) >= SELF_TURN:
        return False
    return _aligned_correlation(sb, vb) < SELF_TURN


ALIGN_SIDE = 48
MAX_SHIFT = 0.1  # of the panel width
MIN_OVERLAP = 0.75
CLOSE_HASH = 6  # unturned panels with hashes this close and an aligned correlation of at least
ALIGNED_CORRELATION = 0.8  # ALIGNED_CORRELATION: the same image recropped, recoloured or re-encoded


def _aligned_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Best correlation over small shifts: the same image cropped a little differently.
    Both panels are scaled to the same width; only overlaps covering most of each count."""
    ha = max(8, round(ALIGN_SIDE * a.shape[0] / a.shape[1]))
    hb = max(8, round(ALIGN_SIDE * b.shape[0] / b.shape[1]))
    ra, rb = resize(a, ha, ALIGN_SIDE), resize(b, hb, ALIGN_SIDE)
    reach = round(MAX_SHIFT * ALIGN_SIDE)
    best = -1.0
    for dy in range(-reach - max(0, hb - ha), reach + max(0, ha - hb) + 1):
        for dx in range(-reach, reach + 1):
            # b shifted by (dx, dy) relative to a
            y0, y1 = max(0, dy), min(ha, hb + dy)
            x0, x1 = max(0, dx), min(ALIGN_SIDE, ALIGN_SIDE + dx)
            if (y1 - y0) * (x1 - x0) < MIN_OVERLAP * min(ha, hb) * ALIGN_SIDE:
                continue
            best = max(best, _correlation(ra[y0:y1, x0:x1], rb[y0 - dy:y1 - dy, x0 - dx:x1 - dx]))
    return best


DETAIL_SIDE = 192  # the shared area is compared at most this large ...
DETAIL_TILES = 4  # ... in a grid of tiles, each judged on its own
DETAIL_SHIFT = 3  # pixels of play between the two at that size
MIN_DETAIL = 0.55  # median tile agreement of fine detail: copies keep it, look-alike fields fall near zero
CHANNEL_SHARED = 0.75  # one colour channel this alike (colour copies are small: their agreement is noisy) ...
CHANNEL_APART = 0.5  # ... and another no more alike than this: one field shown in different channels


def _gauss(x: np.ndarray, sigma: float) -> np.ndarray:
    if keypoints.cv2 is not None:
        return keypoints.cv2.GaussianBlur(np.ascontiguousarray(x, dtype=np.float32), (0, 0), sigma,
                                          borderType=keypoints.cv2.BORDER_REFLECT)
    r = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype(np.float32)
    k /= k.sum()
    pad = np.pad(x.astype(np.float32), r, mode="reflect")
    h, w = x.shape
    v = sum(k[i] * pad[i:i + h, :] for i in range(2 * r + 1))
    return sum(k[j] * v[:, j:j + w] for j in range(2 * r + 1))


def _aligned(match, panels):
    """Panel a, panel b brought onto it as the match aligns them, the shared area, and the two
    colour crops aligned the same way (None for grey images)."""
    i, j, k, _, _, ov = match
    (fa, ba, a), (fb, bb, b) = panels[i], panels[j]
    ca = _colour_crop(fa, ba).astype(np.float32) if fa.color is not None else None
    cb = _colour_crop(fb, bb).astype(np.float32) if fb.color is not None else None
    h, w = a.shape
    if ov is None:
        vb = resize(np.ascontiguousarray(_variants(b)[k]), h, w)
        cmask = None
        if ca is not None and cb is not None:  # compared at the colour copies' own, smaller size
            vcb = np.ascontiguousarray(_variants(cb)[k])
            ch, cw = min(ca.shape[0], vcb.shape[0]), min(ca.shape[1], vcb.shape[1])
            ca = np.stack([resize(ca[:, :, c], ch, cw) for c in range(3)], axis=2)
            cb = np.stack([resize(vcb[:, :, c], ch, cw) for c in range(3)], axis=2)
            cmask = np.ones((ch, cw), bool)
        return a, vb, np.ones((h, w), bool), ca, cb, cmask
    cv2 = keypoints.cv2
    if ov.mirrored:
        a = a[:, ::-1]
        ca = ca[:, ::-1] if ca is not None else None
    warped = cv2.warpAffine(np.ascontiguousarray(b, dtype=np.float32), ov.matrix, (w, h), flags=cv2.INTER_LINEAR)
    inside = cv2.warpAffine(np.ones(b.shape, np.float32), ov.matrix, (w, h)) > 0.99
    if ca is not None and cb is not None:
        ca = cv2.resize(np.ascontiguousarray(ca), (w, h), interpolation=cv2.INTER_LINEAR)
        cb = cv2.resize(np.ascontiguousarray(cb), (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)
        cb = cv2.warpAffine(cb, ov.matrix, (w, h), flags=cv2.INTER_LINEAR)
    return np.ascontiguousarray(a), warped, inside, ca, cb, inside


def _shifts(da: np.ndarray, db: np.ndarray, mask: np.ndarray, reach: float) -> list[tuple[int, int]]:
    """Shifts of b against a to try: the small ones around zero, and around the best shift of the
    whole within `reach` (share of the size), found by cross-correlation."""
    h, w = da.shape
    out = {(dy, dx) for dy in range(-DETAIL_SHIFT, DETAIL_SHIFT + 1) for dx in range(-DETAIL_SHIFT, DETAIL_SHIFT + 1)}
    ry, rx = round(reach * h), round(reach * w)
    if (ry > DETAIL_SHIFT or rx > DETAIL_SHIFT) and mask.any():
        x = np.where(mask, da - da[mask].mean(), 0)
        y = np.where(mask, db - db[mask].mean(), 0)
        size = (2 * h, 2 * w)
        xc = np.fft.irfft2(np.fft.rfft2(x, size) * np.conj(np.fft.rfft2(y, size)), size)
        # xc[dy, dx] = sum a[p + (dy, dx)] * b[p]: a pixel of b at p matches a at p + (dy, dx)
        dys = np.r_[0:ry + 1, -ry:0] % size[0]
        dxs = np.r_[0:rx + 1, -rx:0] % size[1]
        window = xc[np.ix_(dys, dxs)]
        iy, ix = np.unravel_index(int(np.argmax(window)), window.shape)
        py, px = int(np.r_[0:ry + 1, -ry:0][iy]), int(np.r_[0:rx + 1, -rx:0][ix])
        out |= {(py + ey, px + ex) for ey in (-1, 0, 1) for ex in (-1, 0, 1)}
    return sorted(out)


def _tile_detail_info(a: np.ndarray, b: np.ndarray, mask: np.ndarray, reach: float = 0.0) -> tuple[float, int]:
    """(detail_score, active_tiles): agreement of fine detail (band-pass) between two aligned
    panels — median over a grid of tiles inside the shared area, at the best small shift — plus
    how many non-flat tiles contributed. A copy agrees in nearly every tile; look-alike fields
    agree only where they share a frame, a scale bar or a label."""
    ys, xs = np.nonzero(mask)
    if ys.size < 64:
        return 0.0, 0
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my, mx = int(0.05 * (y1 - y0)), int(0.05 * (x1 - x0))
    sl = (slice(y0 + my, y1 - my), slice(x0 + mx, x1 - mx))
    a, b, mask = a[sl], b[sl], mask[sl]
    f = DETAIL_SIDE / max(a.shape)
    if f < 1:
        h, w = max(8, round(a.shape[0] * f)), max(8, round(a.shape[1] * f))
        a, b = resize(a, h, w), resize(b, h, w)
        mask = resize(mask.astype(np.float32), h, w) > 0.99
        if not mask.any():
            return 0.0, 0
    da = _gauss(a, 1.0) - _gauss(a, 3.0)
    db = _gauss(b, 1.0) - _gauss(b, 3.0)
    h, w = da.shape
    best, best_active = 0.0, 0
    for dy, dx in _shifts(da, db, mask, reach):
        pa = (slice(max(0, dy), h + min(0, dy)), slice(max(0, dx), w + min(0, dx)))
        pb = (slice(max(0, -dy), h + min(0, -dy)), slice(max(0, -dx), w + min(0, -dx)))
        sa, sb, sm = da[pa], db[pb], mask[pa] & mask[pb]
        th, tw = sa.shape[0] // DETAIL_TILES, sa.shape[1] // DETAIL_TILES
        if th < 4 or tw < 4:
            if sm.any():
                c = _correlation(sa[sm], sb[sm])
                if c > best:
                    best, best_active = c, 1
            continue
        values = []
        for ty in range(DETAIL_TILES):
            for tx in range(DETAIL_TILES):
                t = (slice(ty * th, (ty + 1) * th), slice(tx * tw, (tx + 1) * tw))
                m = sm[t]
                if m.mean() < 0.8:
                    continue
                x, y = sa[t][m], sb[t][m]
                if x.std() < 0.5 and y.std() < 0.5:  # flat in both: says nothing
                    continue
                values.append(_correlation(x, y))
        if values:
            med = float(np.median(values))
            if med > best:
                best, best_active = med, len(values)
    return best, best_active


def _tile_detail(a: np.ndarray, b: np.ndarray, mask: np.ndarray, reach: float = 0.0) -> float:
    """Agreement of fine detail (band-pass) between two aligned panels."""
    return _tile_detail_info(a, b, mask, reach)[0]


def _channels_apart(ca, cb, mask) -> bool:
    """One field shown in different colour channels (a channel next to the merged view, or two
    stains of one field): one channel agrees and another does not, or is empty in one view."""
    if ca is None or cb is None or mask is None or mask.sum() < 64:
        return False
    values = []
    for c in range(3):
        x, y = ca[:, :, c][mask], cb[:, :, c][mask]
        if x.std() < 3 and y.std() < 3:  # empty in both
            continue
        values.append(_correlation(x, y) if min(x.std(), y.std()) >= 3 else 0.0)
    if len(values) >= 2 and (
        (max(values) >= CHANNEL_SHARED and min(values) <= CHANNEL_APART)
        or (max(values) >= 0.88 and min(values) <= 0.68 and max(values) - min(values) >= 0.28)
    ):
        return True

    # Greyscale brightfield/phase view next to a colour fluorescence Merge of the same field
    xa = ca[mask].astype(np.float32)
    xb = cb[mask].astype(np.float32)
    cha = float(np.percentile(xa.max(axis=1) - xa.min(axis=1), 99.5))
    chb = float(np.percentile(xb.max(axis=1) - xb.min(axis=1), 99.5))
    lo, hi = (cha, chb) if cha < chb else (chb, cha)
    if lo <= 5.0 and hi >= 12.0:
        return True
    lum_corr = _correlation(xa.mean(axis=1), xb.mean(axis=1))
    if lum_corr >= 0.75 and lo <= 22.0 and hi >= 55.0 and hi >= 2.8 * max(1.0, lo):
        return True

    # Single-channel fluorescence (e.g. DAPI/Hoechst/GFP/Calcein) vs Merge with an added stain:
    # exclude shared bright neutral/white or yellow scale bars/labels, then check whether the
    # dominant channel agrees while another channel gains bright spots above linear cross-bleed.
    dark_a = float((xa.max(axis=1) < 65).mean())
    dark_b = float((xb.max(axis=1) < 65).mean())
    both_dark = dark_a >= 0.40 and dark_b >= 0.40
    very_dark = dark_a >= 0.70 and dark_b >= 0.70
    keep = (xa.min(axis=1) < 140) & (xb.min(axis=1) < 140)
    yel_a = (xa[:, 0] > 180) & (xa[:, 1] > 180) & (xa[:, 2] < 80)
    yel_b = (xb[:, 0] > 180) & (xb[:, 1] > 180) & (xb[:, 2] < 80)
    keep_noscale = keep & ~(yel_a & yel_b)
    if int(keep_noscale.sum()) >= 64:
        xak, xbk = xa[keep_noscale], xb[keep_noscale]
    else:
        xak, xbk = xa, xb
    for single, merged in ((xak, xbk), (xbk, xak)):
        own = int(np.argmax(single.std(axis=0)))
        s_own, m_own = single[:, own], merged[:, own]
        if _correlation(s_own, m_own) < 0.68:
            continue
        denom = float(np.dot(s_own, s_own))
        if denom < 1e-6:
            continue
        for c in range(3):
            if c == own:
                continue
            s_c, m_c = single[:, c], merged[:, c]
            alpha = float(np.dot(s_c, s_own)) / denom
            res_s = np.maximum(0.0, s_c - alpha * s_own)
            res_m = np.maximum(0.0, m_c - alpha * m_own)
            exc_s = float(np.percentile(res_s, 99.5))
            exc_m = float(np.percentile(res_m, 99.5))
            if both_dark:
                if (
                    (exc_s < 10.0 and exc_m >= 15.0 and exc_m >= 2.1 * max(1.0, exc_s))
                    or (exc_s < 28.0 and exc_m >= 48.0 and exc_m >= 2.5 * max(4.0, exc_s))
                    or (very_dark and exc_s < 5.0 and exc_m >= 10.0 and exc_m >= 2.8 * max(1.0, exc_s))
                ):
                    return True
                p99_s = float(np.percentile(res_s, 99.0))
                p99_m = float(np.percentile(res_m, 99.0))
                if p99_s < 25.0 and p99_m >= 60.0 and p99_m >= 2.8 * max(1.0, p99_s):
                    return True
            else:
                # Bright/dense single-channel fluorescence (e.g. bright Hoechst/DAPI) vs Merge
                if exc_s < 15.0 and exc_m >= 45.0 and exc_m >= 3.5 * max(1.0, exc_s):
                    return True
    return False


def _is_blot_strip_panel(arr: np.ndarray) -> bool:
    """A wide, light-background single-row Western blot strip (where macro band shapes often
    look alike across unrelated experiments even though fine membrane detail differs)."""
    p = _strip_frame(arr)
    h, w = p.shape
    if w < 1.6 * h or min(h, w) < 16:
        return False
    light = float(np.percentile(p, 90))
    if light < 150:
        return False
    dark = p < light - 40
    dark_share = float(dark.mean())
    if not 0.01 <= dark_share <= 0.55:
        return False
    row_runs = _segments(dark.mean(axis=1) <= 0.05, 2)
    return len(row_runs) == 1


def _full_panel_crop(fig, box, fallback: np.ndarray) -> np.ndarray:
    fg = full_gray(fig)
    if fg is None or fg.shape[0] <= fig.gray.shape[0] * 1.05:
        return fallback
    fy, fx = fg.shape[0] / fig.gray.shape[0], fg.shape[1] / fig.gray.shape[1]
    x0, y0, x1, y1 = box
    crop = fg[round(y0 * fy):round(y1 * fy), round(x0 * fx):round(x1 * fx)]
    return crop.astype(np.float32) if min(crop.shape) >= 16 else fallback


def _local_detail_score(a: np.ndarray, b: np.ndarray, reach: float = MAX_SHIFT) -> float:
    """Locally contrast-normalized fine-detail correlation (band-pass divided by local RMS),
    so membrane grain and fine band edges weigh as much as macro blobs."""
    sa, sb = _strip_frame(a), _strip_frame(b)
    f = min(1.0, 256.0 / max(sa.shape))
    h, w = max(12, round(sa.shape[0] * f)), max(12, round(sa.shape[1] * f))
    sa = resize(sa, h, w)
    sb = resize(np.ascontiguousarray(sb), h, w)
    my, mx = max(2, int(0.05 * h)), max(2, int(0.05 * w))
    if h - 2 * my < 8 or w - 2 * mx < 8:
        return 1.0
    sa, sb = sa[my:h - my, mx:w - mx], sb[my:h - my, mx:w - mx]
    bpa = _gauss(sa, 0.7) - _gauss(sa, 2.0)
    bpb = _gauss(sb, 0.7) - _gauss(sb, 2.0)
    da = bpa / np.sqrt(_gauss(bpa * bpa, 4.0) + 0.25)
    db = bpb / np.sqrt(_gauss(bpb * bpb, 4.0) + 0.25)
    mask = np.ones(da.shape, bool)
    dh, dw = da.shape
    best = -1.0
    for dy, dx in _shifts(da, db, mask, reach):
        pa = (slice(max(0, dy), dh + min(0, dy)), slice(max(0, dx), dw + min(0, dx)))
        pb = (slice(max(0, -dy), dh + min(0, -dy)), slice(max(0, -dx), dw + min(0, -dx)))
        best = max(best, _correlation(da[pa], db[pb]))
    return best


def _panel_entropy(arr: np.ndarray) -> float:
    hist = np.bincount(np.clip(arr, 0, 255).astype(np.int32).ravel() // 8, minlength=32) / max(1, arr.size)
    return float(-np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))


def _overlap_subcrop_is_drawn(arr: np.ndarray, box: tuple[float, float, float, float]) -> bool:
    """Reject keypoint/learned overlaps that only matched a text header, label bar, or drawn
    sub-region attached to a larger photographic panel."""
    h, w = arr.shape
    x0 = max(0, int(round(box[0])))
    y0 = max(0, int(round(box[1])))
    x1 = min(w, int(round(box[2])))
    y1 = min(h, int(round(box[3])))
    sh, sw = y1 - y0, x1 - x0
    if min(sh, sw) < 20 or max(sh, sw) > 12 * min(sh, sw):
        return True
    sub = arr[y0:y1, x0:x1]
    return _drawn(sub)


def _confirm_detail(match, panels) -> tuple[float, int] | None:
    """Confirm a match on fine detail and channel consistency; return (detail_score, active_tiles)
    or None if rejected."""
    ov = match[5]
    if ov is not None:
        pa_arr, pb_arr = panels[match[0]][2], panels[match[1]][2]
        if _overlap_subcrop_is_drawn(pa_arr, ov.box_i) or _overlap_subcrop_is_drawn(pb_arr, ov.box_j):
            return None
    a, b, mask, ca, cb, cmask = _aligned(match, panels)
    reach = MAX_SHIFT if ov is None else 0.0  # whole panels may be cropped a little differently
    detail, active = _tile_detail_info(a, b, mask, reach)
    if detail < MIN_DETAIL:
        return None
    if match[5] is None:
        i, j, k = match[0], match[1], match[2]
        (fa, ba, pa_arr), (fb, bb, pb_arr) = panels[i], panels[j]
        if _is_blot_strip_panel(pa_arr) and _is_blot_strip_panel(pb_arr):
            fa_full = _full_panel_crop(fa, ba, pa_arr)
            fb_full = _full_panel_crop(fb, bb, pb_arr)
            ld = _local_detail_score(fa_full, _variants(fb_full)[k], MAX_SHIFT)
            if ld < STRIP_PANEL_DETAIL:
                return None
            detail = min(detail, ld)
    if not match[2] and _channels_apart(ca, cb, cmask):
        return None
    return detail, active


def _confirmed(match, panels) -> bool:
    """A match stands when the fine detail agrees across the shared area and, unless the copy is
    turned, the two are not one field shown in different colour channels."""
    return _confirm_detail(match, panels) is not None


def _cached_panels(fig, cache: dict | None) -> list[tuple[int, int, int, int]]:
    """Memoized `_panels(fig.gray)` keyed by the current array identity (invalidates if `locate` turns it)."""
    if cache is None:
        return _panels(fig.gray)
    key = ("panels", id(fig.gray))
    boxes = cache.get(key)
    if boxes is None:
        boxes = _panels(fig.gray)
        cache[key] = boxes
    return boxes


def _cached_drawn(fig, box: tuple[int, int, int, int], arr: np.ndarray, cache: dict | None) -> bool:
    """Memoized `_drawn(arr)` shared across `duplication`, `retouch`, and `panelindex`."""
    if cache is None:
        return _drawn(arr)
    key = ("drawn_heur", id(fig.gray), box)
    val = cache.get(key)
    if val is None:
        val = _drawn(arr)
        cache[key] = val
    return bool(val)


def _same_page_overlap(pair: dict) -> bool:
    """True when two matched regions occupy essentially the same rectangle on the same page
    (e.g. two layered PDF XObjects drawn atop one another), which cannot be two separate panels."""
    a, b = pair.get("first") or {}, pair.get("second") or {}
    if a.get("page") is None or a.get("page") != b.get("page"):
        return False
    ba, bb = a.get("bbox"), b.get("bbox")
    if not ba or not bb or len(ba) != 4 or len(bb) != 4:
        return False
    ix0, iy0 = max(ba[0], bb[0]), max(ba[1], bb[1])
    ix1, iy1 = min(ba[2], bb[2]), min(ba[3], bb[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1e-6, (ba[2] - ba[0]) * (ba[3] - ba[1]))
    area_b = max(1e-6, (bb[2] - bb[0]) * (bb[3] - bb[1]))
    union = area_a + area_b - inter
    return (inter / union) >= 0.50


def detect(doc: Document, rules: Rules, *, cache: dict | None = None) -> list[Finding]:
    figures = [f for f in doc.figures if f.gray is not None and len(f.pages) < 3]  # 3+ pages: logos, headers
    cache = {} if cache is None else cache  # keypoints, panel boxes, and embeddings reused across passes/tools
    matches, panels = _match(figures, cache)
    blots = {id(f) for f in figures if _blot_panels(f, cache)} if strips.AVAILABLE else set()
    parts = sharedparts.within(doc) if doc.format in ("webpage", "image") else []
    if not matches and not blots and not parts:
        return []
    involved = {id(panels[i][0]) for m in matches for i in m[:2]}
    figures = [f for f in figures if id(f) in involved | blots]
    before_grays = {id(f): id(f.gray) for f in figures}
    # Where the images are drawn, as they appear; images that are never visible drop out.
    locate(figures)
    figures = [f for f in figures if f.placements or not f.hidden_placements]
    kept_involved = [f for f in figures if id(f) in involved]
    # Only re-run `_match` if `locate()` turned/hid an involved figure or unlocked page-based `_single_band` filtering.
    need_rematch = (
        len(kept_involved) != len(involved)
        or any(id(f.gray) != before_grays.get(id(f)) for f in kept_involved)
        or any(_single_band(panels[i][2], panels[i][0], panels[i][1]) for m in matches for i in m[:2])
    )
    if need_rematch:
        matches, panels = _match(kept_involved, cache)
    matches = _drop_comparison_grids(matches, panels)
    pairs = [_pair(m, panels) for m in matches]
    pairs += _strip_pairs([f for f in figures if id(f) in blots], matches, panels, cache)
    pairs = [p for p in pairs if not _same_page_overlap(p)]
    pairs = _with_parts(pairs, parts)
    if not pairs:
        return []
    _annotate_captions(doc, pairs)
    pairs.sort(key=_pair_sort_key)
    for p in pairs:
        p.pop("_rank", None)
    return [_finding(pairs[:MAX_FINDINGS], len(pairs))]


def _with_parts(pairs: list[dict], parts: list[dict]) -> list[dict]:
    """The pairs found by whole panels and those found by a shared part. A pair found both ways is
    listed once, as the second kind when that shows places that differ."""
    def key(p: dict) -> frozenset:
        return frozenset((p["first"].get("source"), p["second"].get("source")))

    known = {key(p) for p in pairs}
    added = [p for p in parts if key(p) not in known or "differs" in p["first"]]
    edited = {key(p) for p in added if "differs" in p["first"]}
    return [p for p in pairs if key(p) not in edited] + added


def _blot_panels(fig, cache: dict | None = None) -> list[tuple[int, int, int, int]]:
    """Panels of a figure that may show blots or gels (not drawn in flat colour)."""
    key = ("blots", id(fig), id(fig.gray))
    if cache is not None and key in cache:
        return cache[key]
    out = []
    for box in _cached_panels(fig, cache):
        x0, y0, x1, y1 = box
        if (y1 - y0) < 8 or (x1 - x0) < 24:
            continue
        if not strips.blot_like(fig.gray[y0:y1, x0:x1]):
            continue
        if fig.color is not None and strips.even_colour(_colour_crop(fig, box)) >= strips.EVEN_COLOUR:
            continue
        out.append(box)
    if cache is not None:
        cache[key] = out
    return out


def _strip_pairs(figures, matches, panels, cache: dict | None = None) -> list[dict]:
    """Blot strips (rows of bands) shown twice, beyond the panels already matched."""
    found = []
    fig_boxes = [(fig, _blot_panels(fig, cache)) for fig in figures]
    active_figs = [fig for fig, boxes in fig_boxes if boxes]
    fg_map = full_grays(active_figs) if active_figs else {}
    for fig, boxes in fig_boxes:
        if not boxes:
            continue
        ppp = 0.0  # pixels of the grey copy per point on the page; unknown for image files
        if fig.placements:
            px0, _, px1, _ = fig.placements[0][1]
            ppp = fig.gray.shape[1] / max(1e-6, px1 - px0)
        found += strips.strips_of(fig, boxes, fg_map.get(id(fig)), ppp)
    if len(found) < 2:
        return []
    matched = [((panels[i][0], panels[i][1]), (panels[j][0], panels[j][1])) for i, j, *_ in matches]

    def inside(strip, panel):
        fig, (x0, y0, x1, y1) = panel
        cx, cy = (strip.box[0] + strip.box[2]) / 2, (strip.box[1] + strip.box[3]) / 2
        return strip.figure is fig and x0 <= cx <= x1 and y0 <= cy <= y1

    def skip(i, j):
        a, b = found[i], found[j]
        return any((inside(a, p) and inside(b, q)) or (inside(a, q) and inside(b, p)) for p, q in matched)

    return [_strip_pair(m, found) for m in strips.find_copies(found, skip)]


_STRIP_TRANSFORMS = ("identical", "mirrored", "flipped upside down", "rotated 180°")
STRETCHED = 0.15  # a strip matched at more than this change of its width-to-height ratio is reported stretched


def _strip_pair(m, found) -> dict:
    a, b = found[m.i], found[m.j]
    first, second = figure_location(a.figure, m.part_i), figure_location(b.figure, m.part_j)
    changes = [] if m.orientation == 0 else [_STRIP_TRANSFORMS[m.orientation]]
    if abs(np.log(m.scale)) > STRETCHED:
        changes.append(f"stretched sideways ×{1 / m.scale:.2f}")
    if (m.part_i[2] - m.part_i[0]) < 0.6 * (a.box[2] - a.box[0]) or (m.part_j[2] - m.part_j[0]) < 0.6 * (b.box[2] - b.box[0]):
        changes.append("some lanes only")
    return {"first": first.to_dict(), "second": second.to_dict(), "transform": _STRIP_TRANSFORMS[m.orientation],
            "changes": changes, "similarity": round(m.similarity, 3), "detail": round(m.similarity, 3),
            "scale": round(1 / m.scale, 2), "matched_by": "blot strips",
            "_rank": round(m.similarity * (0.5 + 0.5 * m.similarity), 4),
            "text": f"{first.describe()} and {second.describe()}: blot strip, fine-detail similarity "
                    f"{m.similarity:.2f}" + (f", {', '.join(changes)}" if changes else "")}


def _match(figures, cache=None):
    candidates = []  # (figure, box, array) before learned drawn-panel filtering
    for fig in figures:
        bg = _background(fig.gray)
        for box in _cached_panels(fig, cache):
            x0, y0, x1, y1 = box
            arr = fig.gray[y0:y1, x0:x1]
            if _photographic(arr, bg) and not _cached_drawn(fig, box, arr, cache) and not _single_band(arr, fig, box):
                candidates.append((fig, box, arr.astype(np.float32)))
                if len(candidates) >= MAX_PANELS:
                    break
        if len(candidates) >= MAX_PANELS:
            break
    # Batch the single-orientation DINOv2 feature once across all candidates instead of 13 passes per panel.
    panel_types.prefetch_drawn([arr for _, _, arr in candidates], cache)
    panels = [(fig, box, arr) for fig, box, arr in candidates if not panel_types.is_drawn(arr, cache)]
    if len(panels) < 2:
        return [], panels
    small = [resize(a, 32, 32) for _, _, a in panels]
    hashes = np.array([_phash(s) for s in small], dtype=np.uint64)
    variants = np.array([[_phash(v) for v in _variants(s)] for s in small], dtype=np.uint64)
    distance = np.bitwise_count(hashes[:, None, None] ^ variants[None, :, :])  # (n, n, 8)

    matches = []  # (i, j, transform, correlation, scale)
    for i, j in zip(*np.nonzero(np.triu(distance.min(axis=2) <= HASH_DISTANCE, k=1))):
        d = distance[i, j]
        order = [0] + [k for k in np.argsort(d, kind="stable") if k != 0]
        for k in order:  # the identity first when it matches
            if d[k] > HASH_DISTANCE:
                continue
            a, b = _strip_frame(panels[i][2]), _strip_frame(panels[j][2])
            vb = _variants(b)[k]
            ha, wa = a.shape
            hb, wb = vb.shape
            if abs(np.log((ha / wa) / (hb / wb))) > 0.15:
                continue
            corr = _correlation(resize(a, 64, 64), resize(vb, 64, 64))
            if 0.7 <= corr < MIN_CORRELATION:
                corr = max(corr, _aligned_correlation(a, vb))
            # the relaxed bar holds for copies shown the same way round; a turn needs firm evidence
            needed = ALIGNED_CORRELATION if k == 0 and d[k] <= CLOSE_HASH else MIN_CORRELATION
            if corr < needed:
                continue
            if k and (np.bitwise_count(variants[j][0] ^ variants[j][k]) <= HASH_DISTANCE or not _turn_established(panels[j][2], k)):
                k = 0  # the panel looks alike in both orientations: the turn is not established
            if not k and _merged_view(panels[i], panels[j]):
                break  # a channel shown next to the merged view that contains it
            matches.append((int(i), int(j), int(k), corr, max(ha, wa) / max(hb, wb), None))
            break
    if keypoints.AVAILABLE:
        arrays = [a for _, _, a in panels]
        best = {}  # per pair of panels, the transform under which the shared area agrees best
        for ov in keypoints.find_overlaps(arrays, skip={(m[0], m[1]) for m in matches}, cache=cache):
            corr = keypoints.overlap_correlation(arrays[ov.i], arrays[ov.j], ov)
            if NEAR_CORRELATION <= corr < OVERLAP_CORRELATION and ov.stretched is not None:
                ov = dataclasses.replace(ov, matrix=ov.stretched)
                corr = keypoints.overlap_correlation(arrays[ov.i], arrays[ov.j], ov)
            if corr >= OVERLAP_CORRELATION and corr > best.get((ov.i, ov.j), (0,))[0]:
                best[(ov.i, ov.j)] = (corr, ov)
        for corr, ov in best.values():
            turn = ov.turn if _turn_established(arrays[ov.j], ov.turn) else 0
            if not turn and _merged_view(panels[ov.i], panels[ov.j]):
                continue
            matches.append((ov.i, ov.j, turn, corr, ov.scale, ov))
        if embeddings.available():
            matches += _learned_matches(panels, {(m[0], m[1]) for m in matches}, cache)
    confirmed = []
    for m in matches:
        info = _confirm_detail(m, panels)
        if info is not None:
            confirmed.append((*m, info[0], info[1]))
    return confirmed, panels


def _learned_matches(panels, skip, cache) -> list[tuple]:
    """Pairs that learned features propose and a pairwise keypoint match confirms."""
    arrays = [a for _, _, a in panels]
    out = []
    for i, j in embeddings.candidates(arrays, skip=skip, cache=cache):
        # the check matches twice (before and after the images are located): verify each pair once
        key = ("pair", arrays[i].shape, hash(arrays[i].tobytes()), arrays[j].shape, hash(arrays[j].tobytes()))
        if cache is not None and key in cache:
            found = cache[key]
        else:
            found = keypoints.verify_pair(arrays[i], arrays[j])
            if cache is not None:
                cache[key] = found
        if found is None:
            continue
        ov = dataclasses.replace(found, i=i, j=j, method="learned features")
        corr = keypoints.overlap_correlation(arrays[i], arrays[j], ov)
        if corr < OVERLAP_CORRELATION:
            continue
        turn = ov.turn if _turn_established(arrays[j], ov.turn) else 0
        if not turn and _merged_view(panels[i], panels[j]):
            continue
        out.append((i, j, turn, corr, ov.scale, ov))
    return out


GRID_COVERAGE = 0.6  # a copy in a comparison grid shows (nearly) the whole image ...
GRID_SCALE = 1.25  # ... at (nearly) the same size


def _whole_copy(match) -> bool:
    """A match of whole panels at about the same size: not a crop, a zoom or a shifted field."""
    overlap = match[5]
    if overlap is None:
        return True
    return (min(overlap.coverage_i, overlap.coverage_j) >= GRID_COVERAGE
            and 1 / GRID_SCALE <= overlap.scale <= GRID_SCALE)


def _drop_comparison_grids(matches, panels):
    """One image shown three or more times in the same figure, unturned and whole, is a
    method comparison (input, results of several methods), not reuse. Partly overlapping or
    zoomed views of one image presented as different fields are not left out."""
    parent = list(range(len(panels)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def same_figure(i, j):  # sub-panels are often separate images drawn on the same page
        fa, fb = panels[i][0], panels[j][0]
        return fa is fb or bool(fa.origin is fb.origin and fa.placements and fb.placements
                                and fa.placements[0][0] == fb.placements[0][0])

    def member(m):
        return m[2] == 0 and _whole_copy(m) and same_figure(m[0], m[1])

    for m in matches:
        if member(m):
            parent[root(m[0])] = root(m[1])
    groups: dict[int, set[int]] = {}
    for m in matches:
        if member(m):
            groups.setdefault(root(m[0]), set()).update(m[:2])
    grid = {p for members in groups.values() if len(members) >= 3 for p in members}
    return [m for m in matches if not (member(m) and m[0] in grid and m[1] in grid)]


def _pair_sort_key(p: dict) -> tuple[bool, bool, bool, float]:
    return ("differs" not in (p.get("first") or {}), not _is_turned(p), bool(p.get("caption_note")), -float(p.get("_rank", p["similarity"])))


def _pair(match, panels) -> dict:
    i, j, k, corr, scale, overlap = match[:6]
    detail = float(match[6]) if len(match) > 6 else float(corr)
    active = int(match[7]) if len(match) > 7 else DETAIL_TILES * DETAIL_TILES
    (fa, ba, a_arr), (fb, bb, b_arr) = panels[i], panels[j]
    if overlap is not None:  # point at the shared part of each panel
        ba = _within(ba, overlap.box_i)
        bb = _within(bb, overlap.box_j)
    first, second = figure_location(fa, ba), figure_location(fb, bb)
    changes = [] if k == 0 else [_TRANSFORMS[k]]
    if overlap is not None and abs(overlap.angle - 90 * round(overlap.angle / 90)) > 5:
        changes.append(f"turned by {overlap.angle:.0f}°")
    if not 0.8 <= scale <= 1.25:
        changes.append(f"rescaled ×{1 / scale:.2f}")
    if overlap is not None and min(overlap.coverage_i, overlap.coverage_j) < 0.5:
        changes.append("partly overlapping")
    coverage = min(1.0, active / max(1.0, float(DETAIL_TILES * DETAIL_TILES)))
    info_weight = min(1.0, max(0.5, min(_panel_entropy(a_arr), _panel_entropy(b_arr)) / 4.5))
    rank = corr * (0.5 + 0.5 * detail) * (0.65 + 0.35 * coverage) * info_weight
    if overlap is None and _is_blot_strip_panel(a_arr) and _is_blot_strip_panel(b_arr):
        rank *= 0.85  # let richer microscopy/photograph pairs lead over low-texture blot strips
    return {"first": first.to_dict(), "second": second.to_dict(), "transform": _TRANSFORMS[k],
            "changes": changes, "similarity": round(corr, 3), "detail": round(detail, 3),
            "scale": round(1 / scale, 2),
            "matched_by": "whole panel" if overlap is None else overlap.method,
            "_rank": round(rank, 4),
            "text": f"{first.describe()} and {second.describe()}: similarity {corr:.2f}"
                    + (f", {', '.join(changes)}" if changes else "")}


_ZOOM_CUE = re.compile(
    r"\b(?:zoomed(?:\s+(?:in|view|region|image|area))?|magnified(?:\s+(?:view|region|image|area|inset))?|"
    r"enlarged(?:\s+(?:view|region|image|area|inset))?|(?:higher|lower|different)[\-\s]+magnifications?|"
    r"(?:high|low)[\-\s]+power(?:\s+(?:view|field|image|magnification))?|insets?|"
    r"(?:boxed|outlined|highlighted|dashed)\s+(?:area|region|panel|field|box|rectangle|square)|"
    r"(?:white|red|black|yellow|green|blue)\s+(?:box|rectangle|square)|"
    r"close[\-\s]?up|expanded\s+view|detail\s+of)\b",
    re.I,
)
_SAME_SAMPLE_CUE = re.compile(
    r"\b(?:same\s+(?:sample|specimen|tissue|section|field|animal|patient|tumou?r|region|area)|"
    r"different\s+exposures?|(?:short|long|longer|shorter)\s+exposure|"
    r"(?:serial|adjacent|consecutive)\s+sections?)\b",
    re.I,
)
_MAG_VAL = re.compile(r"(?:\b(\d{2,4})\s*(?:×|[xX]\b)|(?:×|\b[xX])\s*(\d{2,4})\b)")
_SCALE_BAR_VAL = re.compile(r"\b(\d+(?:\.\d+)?)\s*(μm|µm|um|mm|nm)\b", re.I)
_SCALE_UNIT_UM = {"nm": 0.001, "μm": 1.0, "µm": 1.0, "um": 1.0, "mm": 1000.0}
_CONTROL_CUE = re.compile(
    r"\b(?:same\s+(?:loading\s+)?control|shared\s+(?:loading\s+)?control|common\s+control|"
    r"reprobed|stripped\s+and\s+reprobed|reproduced\s+from|shown\s+again|"
    r"same\s+as\s+(?:in\s+)?fig(?:ure|\.)?|same\s+blot|identical\s+control)\b",
    re.I,
)
_STRUCTURE_CUE = re.compile(
    r"\b(?:molecular\s+docking|binding\s+(?:mode|pocket|pose|energy|affinity)|"
    r"kcal\s*/\s*mol|pymol|autodock|crystal\s+structure|3d\s+structure|"
    r"ribbon\s+diagram|protein[\-\s]+ligand|docking\s+(?:result|analysis|model))\b",
    re.I,
)
_SCHEMATIC_CUE = re.compile(
    r"\b(?:schematic\s+(?:diagram|illustration|representation|overview|drawing|workflow)|"
    r"graphical\s+abstract|workflow\s+diagram|mechanism\s+diagram|created\s+with\s+biorender)\b",
    re.I,
)
_WETLAB_CUE = re.compile(
    r"\b(?:western\s+blot|immunoblot|blots?\b|immunofluorescence|immunohistochemistry|"
    r"ihc\b|h&e\b|histolog|transwell|colony\s+formation|microscop|micrograph|"
    r"coomassie|cbb\b|sds[\-\s]?page|gel\b|tunel\b|wound[\-\s]healing)\b",
    re.I,
)
_SUPP_FIGURE_CUE = re.compile(
    r"\b(?:supplementary\s+fig(?:ure|\.)?|extended\s+data\s+fig(?:ure|\.)?|"
    r"fig(?:ure|\.)?\s*s\d+|s\d+\s+fig(?:ure|\.)?|appendix\s+fig(?:ure|\.)?|"
    r"supporting\s+information|uncropped\s+(?:western\s+)?(?:blots?|gels?|images?)|"
    r"full[\-\s]length\s+(?:blots?|gels?)|original\s+(?:western\s+)?(?:blots?|gels?)|"
    r"raw\s+(?:blots?|gels?))\b",
    re.I,
)


def _is_supplementary_loc(doc: Document, loc: dict, cache: dict) -> bool:
    fig_name = str(loc.get("figure") or "")
    if fig_name and _SUPP_FIGURE_CUE.search(fig_name):
        return True
    leg = _legend_text_for(doc, loc, cache)
    if leg and _SUPP_FIGURE_CUE.search(leg):
        return True
    page_txt = _page_text_for(doc, loc, cache)
    if page_txt and _SUPP_FIGURE_CUE.search(page_txt):
        # Only count page-level cue when this page has no main-figure caption ("Figure 1." etc.)
        has_main_fig = bool(re.search(r"\bfig(?:ure|\.)?\s*\d+\b", page_txt, re.I))
        if not has_main_fig:
            return True
    return False


def _page_text_for(doc: Document, loc: dict, cache: dict) -> str:
    page = loc.get("page")
    key = ("page_text", page)
    if key in cache:
        return cache[key]
    if page is None:
        text = ""
    else:
        text = " ".join(b.text for b in doc.blocks if b.page == page)
    cache[key] = text
    return text


def _legend_text_for(doc: Document, loc: dict, cache: dict) -> str:
    page = loc.get("page")
    bbox = loc.get("bbox")
    key = (page, tuple(round(v, 1) for v in bbox) if bbox else None)
    if key in cache:
        return cache[key]
    parts: list[str] = []
    if doc.path and doc.format in ("pdf", "latex", "jats"):
        try:
            leg = figure_captions.figure_legend(doc.path, doc.format, page, tuple(bbox) if bbox else None, None)
            if leg and leg.get("text"):
                parts.append(leg["text"])
        except Exception:
            pass
    if not parts and page is not None:
        for b in doc.blocks:
            if b.page == page and re.match(r"^\s*(?:fig(?:ure|\.)?|extended\s+data|supplementary\s+fig)", b.text, re.I):
                parts.append(b.text)
    elif not parts and page is None:
        for b in doc.blocks:
            if re.match(r"^\s*(?:fig(?:ure|\.)?)\s*\d+", b.text, re.I):
                parts.append(b.text)
    text = " ".join(parts)
    cache[key] = text
    return text


def _is_zoom_or_crop(pair: dict) -> bool:
    scale = pair.get("scale", 1.0)
    changes = pair.get("changes") or ()
    return (not 0.8 <= scale <= 1.25) or ("partly overlapping" in changes) or (pair.get("matched_by") != "whole panel")


def _multi_magnification_cue(text: str) -> str | None:
    """Detect paired distinct magnifications (e.g. 100× and 400×) or scale bars (e.g. 200 μm and 50 μm)."""
    if not text:
        return None
    mags = sorted({
        int(m.group(1) or m.group(2))
        for m in _MAG_VAL.finditer(text)
        if 10 <= int(m.group(1) or m.group(2)) <= 2000
    })
    if len(mags) >= 2 and mags[-1] / mags[0] >= 1.5:
        return f"multiple magnifications in legend ({mags[0]}× vs {mags[-1]}×)"
    bars: list[tuple[float, str]] = []
    seen_um: set[float] = set()
    for m in _SCALE_BAR_VAL.finditer(text):
        val = float(m.group(1))
        unit = m.group(2).lower()
        um = round(val * _SCALE_UNIT_UM.get(unit, 1.0), 4)
        if um > 0 and um not in seen_um:
            seen_um.add(um)
            bars.append((um, f"{m.group(1)} {m.group(2)}"))
    if len(bars) >= 2:
        bars.sort(key=lambda x: x[0])
        if bars[-1][0] / bars[0][0] >= 1.5:
            return f"multiple scale bars in legend ({bars[0][1]} vs {bars[-1][1]})"
    return None


def _annotate_captions(doc: Document, pairs: list[dict]) -> None:
    """Annotate every pair with allowed-reuse assessment (`allowed_reuse` vs `needs_review`)
    based on orientation, scale/crop geometry, and figure legend or page context."""
    cache: dict = {}
    for p in pairs:
        legend = " ".join(filter(None, [
            _legend_text_for(doc, p["first"], cache),
            _legend_text_for(doc, p["second"], cache),
        ]))
        page_ctx = " ".join(filter(None, [
            legend,
            _page_text_for(doc, p["first"], cache),
            _page_text_for(doc, p["second"], cache),
        ]))
        # 3D molecular docking figures legitimately show the same receptor at slightly rotated angles,
        # provided the figure/page is not a multi-panel wet-lab figure containing blots or micrographs.
        if p.get("matched_by") != "blot strips" and p["first"].get("page") == p["second"].get("page") and page_ctx:
            if not _WETLAB_CUE.search(legend or page_ctx):
                ms = _STRUCTURE_CUE.search(page_ctx)
                if ms:
                    note = f"3D structure / docking figure ('{ms.group(0)}')"
                    p["caption_note"] = note
                    p["structure_or_schematic"] = True
                    p["reuse_assessment"] = "allowed_reuse"
                    p["reuse_reason"] = note
                    continue
        if _is_turned(p):
            # Never excuse rotated or mirrored wet-lab copies via caption wording
            p["reuse_assessment"] = "needs_review"
            p["reuse_reason"] = "rotated or mirrored copy — not explained as allowed reuse"
            continue
        # Unturned match pairing a main figure with a supplementary / extended-data / uncropped-blot figure
        # (e.g. expanded sample view or raw full-length gel); never excuses supplement-vs-supplement duplicates.
        supp_a = _is_supplementary_loc(doc, p["first"], cache)
        supp_b = _is_supplementary_loc(doc, p["second"], cache)
        if supp_a != supp_b:
            note = "main figure vs. supplementary or uncropped figure"
            p["caption_note"] = note
            p["reuse_assessment"] = "allowed_reuse"
            p["reuse_reason"] = note
            continue
        if legend:
            if p.get("matched_by") != "blot strips" and not _WETLAB_CUE.search(legend):
                msch = _SCHEMATIC_CUE.search(legend)
                if msch:
                    note = f"schematic figure ('{msch.group(0)}')"
                    p["caption_note"] = note
                    p["structure_or_schematic"] = True
                    p["reuse_assessment"] = "allowed_reuse"
                    p["reuse_reason"] = note
                    continue
            m = _CONTROL_CUE.search(legend)
            if m:
                note = f"legend mentions '{m.group(0)}'"
                p["caption_note"] = note
                p["reuse_assessment"] = "allowed_reuse"
                p["reuse_reason"] = f"shared/reprobed control ({note})"
                continue
            if _is_zoom_or_crop(p):
                m = _ZOOM_CUE.search(legend)
                if m:
                    note = f"legend mentions '{m.group(0)}'"
                    p["caption_note"] = note
                    p["reuse_assessment"] = "allowed_reuse"
                    p["reuse_reason"] = f"same sample zoomed/magnified inset ({note})"
                    continue
                mag_note = _multi_magnification_cue(legend)
                if mag_note:
                    p["caption_note"] = mag_note
                    p["reuse_assessment"] = "allowed_reuse"
                    p["reuse_reason"] = f"same sample at different magnification ({mag_note})"
                    continue
            msame = _SAME_SAMPLE_CUE.search(legend)
            if msame:
                note = f"legend mentions '{msame.group(0)}'"
                p["caption_note"] = note
                p["reuse_assessment"] = "allowed_reuse"
                p["reuse_reason"] = f"declared same sample / exposure ({note})"
                continue
        if _is_zoom_or_crop(p) and page_ctx:
            mag_note = _multi_magnification_cue(page_ctx)
            if mag_note and _ZOOM_CUE.search(page_ctx):
                p["caption_note"] = mag_note
                p["reuse_assessment"] = "allowed_reuse"
                p["reuse_reason"] = f"same sample at different magnification ({mag_note})"
                continue
        p["reuse_assessment"] = "needs_review"
        p["reuse_reason"] = (
            "no allowed-reuse cue in legend — verify whether panels show the same sample "
            "(e.g. different magnification, zoom inset, or shared control) or different conditions"
        )


def _is_turned(pair: dict) -> bool:
    return pair["transform"] != "identical" or any(c.startswith("turned by") for c in pair.get("changes", ()))


def _finding(pairs: list[dict], total: int) -> Finding:
    turned = any(_is_turned(p) and not p.get("structure_or_schematic") for p in pairs)
    all_explained = bool(pairs) and not turned and all(p.get("caption_note") for p in pairs)
    n_allowed = sum(1 for p in pairs if p.get("reuse_assessment") == "allowed_reuse")
    n_review = len(pairs) - n_allowed
    first_location = Location.from_dict(pairs[0]["first"])
    edited = any("differs" in p["first"] for p in pairs)
    if edited:
        strength = Strength.MODERATE
        title = f"Image content appears more than once, and one copy was changed ({total} pair{'s' if total > 1 else ''})"
    elif turned:
        strength = Strength.MODERATE
        title = f"Image content appears more than once, rotated or mirrored ({total} pair{'s' if total > 1 else ''})"
    elif all_explained:
        strength = Strength.INFO
        title = f"Image content appears more than once — likely allowed reuse (zoom/magnification, schematic, structure or shared control; {total} pair{'s' if total > 1 else ''})"
    else:
        strength = Strength.WEAK
        title = f"Image content appears more than once ({total} pair{'s' if total > 1 else ''})"
    ev_parts = [p["text"] + (f" [{p['caption_note']}]" if p.get("caption_note") else "") for p in pairs[:5]]
    return Finding(
        detector=NAME, category="image_duplication",
        strength=strength,
        title=title, evidence="; ".join(ev_parts) + ("; …" if total > 5 else ""),
        location=first_location,
        explanation=("Panels with the same image content, in whole or in part. Check whether this is allowed reuse "
                     "(same sample at different magnification or scale bar, boxed zoom inset, declared shared/reprobed "
                     "loading control, different exposure, or main vs. uncropped supplementary figure) versus unexplained "
                     "duplication across different samples, treatments, or experiments. A rotated or mirrored wet-lab "
                     "copy is never explained as a zoom or shared control and weighs more. Compare the panels, scale bars, "
                     "and figure legend." + (" " + sharedparts.DIFFERS if edited else "")),
        details={
            "pairs": pairs,
            "total_pairs": total,
            "caption_explained": all_explained,
            "reuse_summary": {
                "allowed_reuse_pairs": n_allowed,
                "needs_review_pairs": n_review,
                "all_allowed_reuse": bool(pairs) and n_review == 0,
            },
        },
    )


def _within(panel_box, part):
    """A box inside a panel, given relative to the panel, in the figure's coordinates."""
    x0, y0 = panel_box[0], panel_box[1]
    return (x0 + part[0], y0 + part[1], x0 + part[2], y0 + part[3])
