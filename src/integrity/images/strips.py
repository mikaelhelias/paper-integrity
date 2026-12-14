# SPDX-License-Identifier: AGPL-3.0-or-later
"""Blot strips: rows of bands in western blots and gels, compared with each other.

Loading-control strips look alike as whole images (a few dark bands on a light membrane) and
carry too few keypoints, so the panel check cannot tell a reused strip from a look-alike. Here
each row of bands is cut out at the image's full resolution, scaled to a common band height,
and matched against every other strip: first by its lane profile (ink summed down each
column) over orientation, horizontal scale and offset, then in two dimensions, then on fine
detail (band edges, specks, scratches and background texture, each counted by its local
contrast). Look-alike strips agree on band positions and shapes but not on fine detail; a
copy agrees on both, also when stretched, mirrored, turned or cut to fewer lanes.

Needs OpenCV (the `images` extra); without it, `find_copies` returns nothing."""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .ops import segments as _segments

cv2: Any
try:
    cv2 = importlib.import_module("cv2")
except ImportError:  # optional dependency
    cv2 = None

AVAILABLE = cv2 is not None

H = 24  # strips are matched at this height (band row plus half a band above and below) ...
FINE = 48  # ... and their fine detail at this height
SCALES = np.exp(np.linspace(np.log(0.4), np.log(2.5), 31))  # horizontal stretch of one strip against another
MIN_BAND_PT = 1.2  # band height on the page
MIN_STRIP_PT = 18  # strip width on the page
MIN_LANES = 2  # single bands look alike: a match between two says little
EVEN_COLOUR = 0.3  # share of a panel in flat saturated colour: drawn bars and boxes
MAX_STRIPS = 150
PROFILE_FLOOR = 0.8
MATCH_2D = 0.9  # copies agree in 2D at 0.95 and more; only such pairs are compared on fine detail
MIN_DETAIL = 0.8  # fine-detail agreement of a copy; look-alike strips stay below
MIN_DETAIL_TWO_LANE_TRANSFORMED = 0.86  # 2-lane strips stretched/mirrored have extra freedom; require tighter detail
TURN_MARGIN = 0.1  # a turned match must agree this much better than the best unturned one
# orientations of the second strip: as is, mirrored (left-right), flipped (upside down), turned 180°
ORIENTATIONS = ("as is", "mirrored", "flipped", "turned 180")


@dataclass
class Strip:
    figure: object
    box: tuple[float, float, float, float]  # in the figure's grey copy
    ink: np.ndarray  # band signal at full resolution
    lanes: list[float]  # lane centres, as shares of the strip's width
    n24: Any = field(repr=False, default=None)
    profile: Any = field(repr=False, default=None)
    profile_cs: Any = field(repr=False, default=None)  # (ca, caa) prefix sums for `profile`
    variants: Any = field(repr=False, default=None)  # (rows, lengths, rows_rev, cb, cbb)
    n48: Any = field(repr=False, default=None)
    _detail48: Any = field(repr=False, default=None)
    _pa_fft: dict[int, np.ndarray] = field(repr=False, default_factory=dict)
    _rows_fft: dict[int, np.ndarray] = field(repr=False, default_factory=dict)

    @property
    def detail48(self) -> np.ndarray:
        if self._detail48 is None:
            self._detail48 = _detail(self.n48)
        return self._detail48


@dataclass
class StripMatch:
    i: int
    j: int
    orientation: int  # of strip j, index into ORIENTATIONS
    scale: float  # horizontal stretch that makes strip j match strip i, both at the same band height
    similarity: float  # fine-detail agreement
    part_i: tuple[float, float, float, float]  # shared part, in each figure's grey copy
    part_j: tuple[float, float, float, float]


def _fast_gradient(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2D finite-difference gradient matching `np.gradient(p)` without wrapper overhead."""
    gy = np.empty_like(p)
    gy[0] = p[1] - p[0]
    gy[-1] = p[-1] - p[-2]
    if p.shape[0] > 2:
        gy[1:-1] = (p[2:] - p[:-2]) * np.float32(0.5)
    gx = np.empty_like(p)
    gx[:, 0] = p[:, 1] - p[:, 0]
    gx[:, -1] = p[:, -1] - p[:, -2]
    if p.shape[1] > 2:
        gx[:, 1:-1] = (p[:, 2:] - p[:, :-2]) * np.float32(0.5)
    return gy, gx


def _u8_quantiles(p_u8: np.ndarray) -> tuple[float, float, float]:
    """Fast 2nd, 50th, 98th percentiles of a uint8 array via a 256-bin histogram."""
    hist = np.bincount(p_u8.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    n = int(cdf[-1])
    return (
        float(np.searchsorted(cdf, 0.02 * n)),
        float(np.searchsorted(cdf, 0.50 * n)),
        float(np.searchsorted(cdf, 0.98 * n)),
    )


def ink_image(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Band signal: how much darker (on a dark background, brighter) each pixel is than the
    membrane around it, and that background. The background is taken per column (most of a
    column is background) and smoothed along the strip, so uneven exposure is not signal."""
    if p.dtype == np.uint8:
        lo, med, hi = _u8_quantiles(p)
        pf = p.astype(np.float32)
    else:
        pf = p if p.dtype == np.float32 else p.astype(np.float32)
        lo, med, hi = np.percentile(pf, (2, 50, 98))
    dark = med - lo >= hi - med  # bands are the long tail of the grey levels
    # Compute column 85th/15th percentile directly via partition on (h, w) without percentile wrapper overhead
    h = pf.shape[0]
    pos = (0.85 if dark else 0.15) * (h - 1)
    idx_lo = int(pos)
    idx_hi = min(h - 1, idx_lo + 1)
    if idx_lo == idx_hi:
        col = np.partition(pf, idx_lo, axis=0)[idx_lo]
    else:
        part = np.partition(pf, (idx_lo, idx_hi), axis=0)
        frac = np.float32(pos - idx_lo)
        col = part[idx_lo] + frac * (part[idx_hi] - part[idx_lo])
    k = max(3, pf.shape[1] // 20) | 1
    col = np.convolve(np.pad(col, k // 2, mode="edge"), np.ones(k, dtype=np.float32) / np.float32(k), mode="valid")
    bg = col[None, :].astype(np.float32, copy=False)
    return ((bg - pf) if dark else (pf - bg)), bg


def blot_like(p: np.ndarray) -> bool:
    """Whether a panel of the grey copy may show a blot or gel: some band signal, and not
    a drawing (evenly filled areas, a noise-free background, lettering)."""
    h, w = p.shape
    if h < 8 or w < 24:
        return False
    # Exact early exit: if total dynamic range < 40, |p - bg| can never reach 40.
    if float(p.max()) - float(p.min()) < 40.0:
        return False
    ink, bg = ink_image(p)
    if not 0.02 <= float((ink >= 40).mean()) <= 0.7:
        return False
    pf = p if p.dtype == np.float32 else p.astype(np.float32)
    gy, gx = _fast_gradient(pf)
    still = (np.abs(gx) < 0.5) & (np.abs(gy) < 0.5)
    inner = (pf > 10) & (pf < 245)
    if float((still & inner).sum() / max(1, int(inner.sum()))) > 0.3:
        return False
    back = np.abs(pf - bg) <= 15
    if float((still & back).sum() / max(1, int(back.sum()))) > 0.7:
        return False
    return float((np.hypot(gx, gy) > 40).mean()) <= 0.25


def even_colour(color: np.ndarray | None) -> float:
    """Share of a colour crop in up to four evenly filled saturated colours (bars, boxes).
    Fluorescence images vary in brightness and mostly do not count."""
    if color is None or not color.size:
        return 0.0
    c = color.reshape(-1, 3).astype(np.float32)
    top, low = c.max(axis=1), c.min(axis=1)
    sat = (top > 50) & (top - low > 0.3 * top)
    if sat.sum() < 20:
        return 0.0
    q = (c[sat] // 16).astype(int)
    counts = np.bincount(q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2])
    even = np.zeros(len(c), bool)
    for code in np.argsort(counts)[::-1][:4]:
        if counts[code] < 0.05 * sat.sum():
            break
        ref = np.array([code // 256, (code // 16) % 16, code % 16]) * 16 + 8
        even |= sat & (np.abs(c - ref).max(axis=1) <= 20)
    return float(even.mean())


def _band_rows(ink: np.ndarray, px_per_pt: float) -> list[tuple[int, int, int]]:
    """(top, bottom, band height) of each row of bands: rows with band signal, separated by
    background, holding bands wider than tall side by side; frame lines and even smears left out."""
    mask = ink >= max(15.0, 0.3 * float(ink.max()))
    rows = mask.mean(axis=1) >= 0.03
    out = []
    for a, b in _segments(~rows, 2):
        r = np.flatnonzero(rows[a:b])
        if r.size == 0:
            continue
        a, b = a + r[0], a + r[-1] + 1
        bh = b - a
        if bh < 4 or bh < MIN_BAND_PT * px_per_pt:
            continue
        cols = mask[a:b].mean(axis=0) >= 0.2
        runs = [(s, e) for s, e in _segments(~cols, 2) if cols[s:e].any()]
        if not runs or runs[-1][1] - runs[0][0] < 1.5 * bh or np.median([e - s for s, e in runs]) < bh:
            continue
        sums = ink[a:b].sum(axis=0)
        if cols.mean() >= 0.9 and sums.std() < 0.15 * sums.mean():
            continue  # a frame line or an even smear
        out.append((a, b, bh))
    return out


def _solid(mask: np.ndarray, bh: int) -> float:
    """Share of the band signal that survives an erosion by a sixth of the band height:
    bands are solid blobs; lettering and thin lines vanish."""
    r = max(1, bh // 6)
    m = mask.astype(np.uint8)
    return float(cv2.erode(m, np.ones((2 * r + 1, 2 * r + 1), np.uint8)).sum() / max(1, m.sum()))


MIN_GRAIN = 0.2  # grey levels of pixel-to-pixel variation in the membrane around the bands
MAX_STRAIGHT_EDGES = 6  # columns where the band signal starts or stops over most of the row's height
MIN_BAND_ASPECT = 1.3  # bands are wider than tall; dots, stars, circles and lettering are not


def _drawn_row(crop: np.ndarray) -> bool:
    """A row of drawn shapes rather than bands: no background around the marks or a noise-free
    one (lines, charts, tables), many straight vertical edges (heat-map cells), or marks no
    wider than tall."""
    signal = np.clip(crop, 0, None)
    mask = signal >= max(15.0, 0.3 * float(signal.max()))
    far = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0  # background away from bands
    if far.sum() <= 30:
        return True  # no membrane around the marks: a line or a frame filling the row
    grain = np.abs(crop - cv2.blur(crop, (3, 3)))
    if float(np.median(grain[far])) < MIN_GRAIN:
        return True
    cols = mask.mean(axis=0)
    if int((np.abs(np.diff(cols)) > 0.6).sum()) >= MAX_STRAIGHT_EDGES:
        return True
    bh = int((mask.mean(axis=1) >= 0.03).sum()) or 1
    edges = np.diff(np.concatenate([[0], (cols >= 0.2).astype(np.int8), [0]]))
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)  # widths of the bands along the row
    return not runs.size or float(np.median(runs)) < MIN_BAND_ASPECT * bh


def strips_of(fig, panels, full: np.ndarray | None, px_per_pt: float) -> list[Strip]:
    """The rows of bands in the given panels of a figure (boxes in its grey copy). `full` is
    the image at full resolution, turned like the grey copy (None: the grey copy is used)."""
    out = []
    fx = full.shape[1] / fig.gray.shape[1] if full is not None else 1.0
    fy = full.shape[0] / fig.gray.shape[0] if full is not None else 1.0
    for box in panels:
        x0, y0, x1, y1 = box
        if full is not None and fx > 1.05:
            p = full[round(y0 * fy):round(y1 * fy), round(x0 * fx):round(x1 * fx)]
            scale = fy
        else:
            p, scale = fig.gray[y0:y1, x0:x1], 1.0
        if min(p.shape) < 8:
            continue
        ink, _ = ink_image(p)
        signal = np.clip(ink, 0, None)
        thr = max(15.0, 0.3 * float(signal.max()))
        ppp = px_per_pt * scale
        for a, b, bh in _band_rows(signal, ppp):
            if _solid(signal[a:b] >= thr, bh) < 0.2:
                continue
            if signal.shape[1] < MIN_STRIP_PT * ppp:
                continue
            cols = (signal[a:b] >= thr).mean(axis=0) >= 0.2
            lanes = [(s + e) / 2 / cols.size for s, e in _segments(~cols, 2) if cols[s:e].any() and e - s >= bh / 2]
            if len(lanes) < MIN_LANES:
                continue
            pad = bh // 2
            top, bot = a - pad, b + pad
            crop = ink[max(0, top):min(ink.shape[0], bot)]
            crop = np.pad(crop, ((max(0, -top), max(0, bot - ink.shape[0])), (0, 0)))  # background beyond the panel
            if crop.shape[1] > 25 * crop.shape[0] or _drawn_row(crop.astype(np.float32)):
                continue
            sbox = (float(x0), y0 + max(0, top) / scale, float(x1), y0 + min(ink.shape[0], bot) / scale)
            out.append(_prepare(Strip(fig, sbox, crop.astype(np.float32), lanes)))
    return out


def _norm(ink: np.ndarray, h: int) -> np.ndarray:
    w = max(4, round(ink.shape[1] * h / ink.shape[0]))
    return cv2.resize(ink, (w, h), interpolation=cv2.INTER_AREA if ink.shape[0] > h else cv2.INTER_LINEAR)


def _detail(x: np.ndarray) -> np.ndarray:
    """Fine detail divided by its local strength: faint texture counts as much as band edges."""
    bp = cv2.GaussianBlur(x, (0, 0), 0.7) - cv2.GaussianBlur(x, (0, 0), 2.0)
    return bp / np.sqrt(cv2.GaussianBlur(bp * bp, (0, 0), 4.0) + 0.25)


def _prepare(s: Strip) -> Strip:
    s.n24 = _norm(s.ink, H)
    s.profile = np.clip(s.n24, 0, None).sum(axis=0).astype(np.float64)
    s.profile_cs = (np.concatenate([[0.0], np.cumsum(s.profile)]),
                    np.concatenate([[0.0], np.cumsum(s.profile * s.profile)]))
    s.variants = _variants(s.profile)
    s.n48 = _norm(s.ink, FINE)
    return s


def _orient(a: np.ndarray, k: int) -> np.ndarray:
    return (a, a[:, ::-1], a[::-1], a[::-1, ::-1])[k]


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float32).ravel()
    bf = np.asarray(b, dtype=np.float32).ravel()
    af = af - af.mean()
    bf = bf - bf.mean()
    va = float(np.dot(af, af))
    vb = float(np.dot(bf, bf))
    return float(np.dot(af, bf)) / float(np.sqrt(va * vb)) if va > 1e-12 and vb > 1e-12 else 0.0


def _variants(profile: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The profile at every scale, as is and mirrored, as rows of zero-padded arrays, with their
    lengths, reversed copy, and precomputed prefix sums."""
    lengths = np.array([max(4, round(len(profile) * s)) for s in SCALES for _ in (0, 1)])
    rows = np.zeros((len(lengths), int(lengths.max())), np.float64)
    for r, wb in enumerate(lengths):
        p = profile[::-1] if r % 2 else profile
        rows[r, :wb] = np.interp(np.linspace(0, len(p) - 1, wb), np.arange(len(p)), p)
    rows_rev = np.ascontiguousarray(rows[:, ::-1])
    cb = np.concatenate([np.zeros((len(rows), 1)), np.cumsum(rows, axis=1)], axis=1)
    cbb = np.concatenate([np.zeros((len(rows), 1)), np.cumsum(rows * rows, axis=1)], axis=1)
    return rows, lengths, rows_rev, cb, cbb


def _profile_candidates(a: Strip, b: Strip, top: int = 4) -> list[tuple[float, int, float, int]]:
    """(agreement, mirrored, scale, offset) of the best lane-profile matches, distinct in scale:
    normalised correlation of a's profile with each scaled and mirrored variant of b's, at every
    offset t (b's start at a's index t), all variants in one batch of FFTs."""
    pa = a.profile
    rows, lengths, rows_rev, cb, cbb = b.variants
    na, nb = len(pa), rows.shape[1]
    n = na + nb - 1
    nf = 1 << (n - 1).bit_length()
    pa_f = a._pa_fft.get(nf)
    if pa_f is None:
        pa_f = np.fft.rfft(pa, nf)
        a._pa_fft[nf] = pa_f
    rows_f = b._rows_fft.get(nf)
    if rows_f is None:
        rows_f = np.fft.rfft(rows_rev, nf, axis=1)
        b._rows_fft[nf] = rows_f
    sab = np.fft.irfft(pa_f[None, :] * rows_f, nf, axis=1)
    # rows are padded at their end, so b's start lines up with a's index t for every row alike
    t = np.broadcast_to(np.arange(-(nb - 1), na)[None, :], (len(rows), n))
    sab = sab[:, :n]
    wb = lengths[:, None]
    lo_a, hi_a = np.clip(t, 0, na), np.clip(t + wb, 0, na)
    lo_b, hi_b = lo_a - t, hi_a - t
    width = hi_a - lo_a
    ca, caa = a.profile_cs
    sa, saa = ca[hi_a] - ca[lo_a], caa[hi_a] - caa[lo_a]
    lo_b, hi_b = np.clip(lo_b, 0, nb), np.clip(hi_b, 0, nb)
    sb = np.take_along_axis(cb, hi_b, 1) - np.take_along_axis(cb, lo_b, 1)
    sbb = np.take_along_axis(cbb, hi_b, 1) - np.take_along_axis(cbb, lo_b, 1)
    cnt = np.maximum(1, width)
    va = saa - sa * sa / cnt
    vb = sbb - sb * sb / cnt
    valid_var = (va > 1e-9) & (vb > 1e-9)
    with np.errstate(invalid="ignore", divide="ignore"):
        ncc = np.where(valid_var, (sab - sa * sb / cnt) / np.sqrt(np.where(valid_var, va * vb, 1.0)), -1.0)
    ncc[(width < np.maximum(2 * H, 0.45 * np.minimum(na, wb))) | (width <= 0)] = -1
    best = ncc.argmax(axis=1)
    found = [(float(ncc[r, best[r]]), r % 2, r // 2, int(t[r, best[r]])) for r in range(len(rows))]
    found.sort(reverse=True)
    out: list[tuple[float, int, int, int]] = []
    for c, m, n, shift in found:
        if c < PROFILE_FLOOR or len(out) >= top:
            break
        if not any(m == m2 and abs(n - n2) < 2 for _, m2, n2, _ in out):
            out.append((c, m, n, shift))
    return [(c, m, float(SCALES[n]), shift) for c, m, n, shift in out]


def _slices(h: int, wa: int, wb: int, dy: int, t: int):
    ya, yb = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    lo, hi = max(0, t), min(wa, t + wb)
    if hi - lo < 8:
        return None
    return (ya, slice(lo, hi)), (yb, slice(lo - t, hi - t))


def _scaled(arr: np.ndarray, s: float, h: int) -> np.ndarray:
    return cv2.resize(arr, (max(4, round(arr.shape[1] * s)), h), interpolation=cv2.INTER_LINEAR)


def _check_2d(a: Strip, b: Strip, cand) -> list[tuple[float, int, float, int, int]]:
    """Best 2D agreement for a profile match over small shifts, once for each way up."""
    _, m, s, t0 = cand
    out = []
    for k in ((1, 3) if m else (0, 2)):
        bs = _scaled(_orient(b.n24, k), s, H)
        best = None
        # shifts along the strip first, then up and down around the best one
        for dy, dts in ((0, range(-2, 3)), (None, None)):
            if dy is None:
                if best is None:
                    break
                tc = best[4]
                pts = [(y, tc + d) for y in (-2, -1, 1, 2) for d in (-1, 0, 1)]
            else:
                pts = [(0, t0 + d) for d in (dts or ())]
            for y, t in pts:
                sl = _slices(H, a.n24.shape[1], bs.shape[1], y, t)
                if sl is not None:
                    c = _ncc(a.n24[sl[0]], bs[sl[1]])
                    if best is None or c > best[0]:
                        best = (c, k, s, y, t)
        if best is not None:
            out.append(best)
    return out


def _refine(a: Strip, b: Strip, al) -> tuple[float, int, float, int, int] | None:
    """Best fine-detail agreement near an alignment, at the fine height: (score, orientation,
    scale, vertical shift, offset)."""
    _, k, s, dy0, t0 = al
    f = FINE / H
    bo = _orient(b.n48, k)
    maps: dict[float, np.ndarray] = {}

    def score(ds, dy, t):
        if ds not in maps:
            maps[ds] = _detail(_scaled(bo, s * ds, FINE))
        sl = _slices(FINE, a.n48.shape[1], maps[ds].shape[1], dy, t)
        return None if sl is None else _ncc(a.detail48[sl[0]], maps[ds][sl[1]])

    def search(ds, centre, reach_y, reach_t, best):
        for dy in range(centre[0] - reach_y, centre[0] + reach_y + 1):
            for t in range(centre[1] - reach_t, centre[1] + reach_t + 1):
                v = score(ds, dy, t)
                if v is not None and (best is None or v > best[0]):
                    best = (v, k, s * ds, dy, t)
        return best

    # shifts at the found scale, then the neighbouring scales at the best height, where a
    # change of width moves the best offset by a few pixels
    best = search(1.0, (round(dy0 * f), round(t0 * f)), 1, 2, None)
    if best is None:
        return None
    centre = (best[3], best[4])
    for ds in (0.985, 1.015, 0.97, 1.03):
        best = search(ds, centre, 0, 3, best)
    return best


def _shared_lanes(a: Strip, b: Strip, k: int, s: float, t: int) -> int:
    wa, wb = a.n48.shape[1], max(4, round(b.n48.shape[1] * s))
    lo, hi = max(0, t), min(wa, t + wb)
    na = sum(lo <= c * wa <= hi for c in a.lanes)
    nb = sum(lo <= t + (1 - c if k in (1, 3) else c) * wb <= hi for c in b.lanes)
    return min(na, nb)


def compare(a: Strip, b: Strip) -> tuple[float, int, float, int] | None:
    """(similarity, orientation, scale, offset) of the best match of strip b onto strip a with at
    least two lanes shared, or None. The orientation is the unturned one unless a turned
    match agrees clearly better."""
    cands = _profile_candidates(a, b)
    if not cands:
        return None
    aligned = sorted((c for cand in cands for c in _check_2d(a, b, cand) if c[0] >= MATCH_2D), reverse=True)
    checked = aligned[:2]
    unturned = next((c for c in aligned if c[1] == 0), None)
    if unturned is not None and unturned not in checked:
        checked.append(unturned)  # a turn counts only against the best unturned match
    per_turn: dict[int, tuple] = {}
    for c in checked:
        r = _refine(a, b, c)
        if r is None or _shared_lanes(a, b, r[1], r[2], r[4]) < MIN_LANES:
            continue
        if r[1] not in per_turn or r[0] > per_turn[r[1]][0]:
            per_turn[r[1]] = r
    if not per_turn:
        return None
    best = max(per_turn.values())
    if best[1] != 0 and 0 in per_turn and best[0] - per_turn[0][0] < TURN_MARGIN:
        best = per_turn[0]
    return best[0], best[1], best[2], best[4]


def _part(strip: Strip, lo: float, hi: float, mirrored: bool) -> tuple[float, float, float, float]:
    """The columns lo..hi (shares of the strip's width) of a strip, in its figure's grey copy."""
    if mirrored:
        lo, hi = 1 - hi, 1 - lo
    x0, y0, x1, y1 = strip.box
    return (x0 + lo * (x1 - x0), y0, x0 + hi * (x1 - x0), y1)


def find_copies(strips: list[Strip], skip=None) -> list[StripMatch]:
    """Pairs of strips that show the same bands (at least two lanes), within one paper.
    `skip(i, j)` leaves out pairs already accounted for."""
    if not AVAILABLE:
        return []
    strips = strips[:MAX_STRIPS]
    out = []
    for i in range(len(strips)):
        for j in range(i + 1, len(strips)):
            a, b = strips[i], strips[j]
            if a.figure is b.figure and _overlap(a.box, b.box):
                continue  # rows of one panel that share pixels
            if skip is not None and skip(i, j):
                continue
            r = compare(a, b)
            if r is None or r[0] < MIN_DETAIL:
                continue
            sim, k, s, t = r
            if _shared_lanes(a, b, k, s, t) <= MIN_LANES and (k != 0 or abs(np.log(s)) > 0.15) and sim < MIN_DETAIL_TWO_LANE_TRANSFORMED:
                continue
            wa, wb = a.n48.shape[1], max(4, round(b.n48.shape[1] * s))
            lo, hi = max(0, t), min(wa, t + wb)
            out.append(StripMatch(i, j, k, s, sim,
                                  _part(a, lo / wa, hi / wa, False),
                                  _part(b, (lo - t) / wb, (hi - t) / wb, k in (1, 3))))
    return out


def _overlap(p, q) -> bool:
    return min(p[2], q[2]) > max(p[0], q[0]) and min(p[3], q[3]) > max(p[1], q[1])
