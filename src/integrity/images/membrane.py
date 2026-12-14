# SPDX-License-Identifier: AGPL-3.0-or-later
"""Blot membranes: where they are in an image, and the faint texture of their background.

The background of a real blot (film grain, membrane texture, dust, uneven exposure) is never the
same twice. The texture is read with the bands left out, so two images can be compared by their
background alone: the same background under different bands means that at least one of the two
was put together from the other, or both from a third image."""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import numpy as np

_cv2: Any
try:
    _cv2 = importlib.import_module("cv2")
    _cv2.setNumThreads(1)
except ImportError:
    _cv2 = None

AVAILABLE = _cv2 is not None

PAGE_WHITE = 250  # lighter than this is the page around a membrane, not the membrane
MIN_SIDE = 20  # pixels; shorter sides carry too little background
MIN_SHARE = 0.03  # of the image
MIN_FILL = 0.80  # a membrane fills its bounding box
MIN_LEVEL = 80  # darker backgrounds are fluorescence images or stained gels, not chemiluminescence blots
BACKGROUND_REACH = 14.0  # grey levels around the membrane's own tone that still are background
MIN_BACKGROUND = 0.35  # of the membrane: with less, bands and smears leave nothing to compare
GRID_LINES = 6  # straight lines this many both ways are the grid of a chart
GRID_LENGTH = 0.5  # of the side that a line must run along
GRID_DEPTH = 3  # grey levels darker than both sides: the seams of compression blocks are 1 or 2

HEIGHT = 256  # backgrounds are compared at this height


@dataclass
class Membrane:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in the image
    level: float  # grey level of the background
    gray: np.ndarray  # the membrane itself, uint8
    background: np.ndarray  # bool: away from bands, marks and the border


def _level(g: np.ndarray) -> float:
    counts = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    counts[PAGE_WHITE + 2:] = 0
    smooth = np.convolve(counts, np.ones(7), "same")
    return float(np.argmax(smooth))


def _tones(soft: np.ndarray) -> list[int]:
    """The flat tones of an image, light to dark: page, tinted margins, membranes."""
    counts = np.bincount(soft.ravel(), minlength=256).astype(np.float64)
    smooth = np.convolve(counts, np.ones(5), "same")
    out: list[int] = []
    for v in np.argsort(-smooth):
        if smooth[v] < 0.02 * soft.size or len(out) >= 5:
            break
        if all(abs(int(v) - o) >= 6 for o in out):
            out.append(int(v))
    return sorted(out, reverse=True)


def _boxes(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Filled rectangles darker than what surrounds them. The page may be white or tinted, so each
    flat tone is tried in turn against the next lighter one."""
    h, w = gray.shape
    soft = _cv2.blur(gray, (3, 3))
    tones = _tones(soft)
    k = max(5, round(min(h, w) * 0.03) | 1)
    found: list[tuple[int, int, int, int]] = []
    for light, dark in zip(tones, tones[1:]):
        if dark < MIN_LEVEL:
            break
        mask = (soft < (light + dark) / 2).astype(np.uint8)
        opened = _cv2.morphologyEx(mask, _cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        n, _, stats, _ = _cv2.connectedComponentsWithStats(opened, connectivity=4)
        for i in range(1, n):
            x, y, bw, bh, area = (int(v) for v in stats[i][:5])
            if min(bw, bh) >= MIN_SIDE and area >= MIN_SHARE * h * w and area >= MIN_FILL * bw * bh \
                    and (np.abs(soft[y:y + bh, x:x + bw].astype(np.int16) - dark) <= BACKGROUND_REACH).mean() >= MIN_BACKGROUND:
                # mostly of the membrane's tone: a dense ladder or smear is a dark rectangle too
                found.append((x, y, x + bw, y + bh))
    if not found:
        return [(0, 0, w, h)]  # the membrane fills the image
    found.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    out: list[tuple[int, int, int, int]] = []
    for b in found:  # a rectangle around one already kept is its margin
        if not any(min(b[2], o[2]) > max(b[0], o[0]) and min(b[3], o[3]) > max(b[1], o[1]) for o in out):
            out.append(b)
    return sorted(out, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))

def _ruled(g: np.ndarray) -> bool:
    """Thin straight lines across the whole area in both directions: the grid of a chart."""
    for lines in (g.astype(np.float32), g.T.astype(np.float32)):
        darker = np.minimum(lines[:-4], lines[4:]) - lines[2:-2]  # than both sides of the line
        on = np.flatnonzero((darker >= GRID_DEPTH).mean(axis=1) >= GRID_LENGTH)
        if len(on) == 0 or 1 + int((np.diff(on) > 2).sum()) < GRID_LINES:
            return False
    return True


def membranes(gray: np.ndarray) -> list[Membrane]:
    """Light, smooth-backgrounded rectangles of an image: the membranes of its blots."""
    if _cv2 is None or gray is None or min(gray.shape) < MIN_SIDE:
        return []
    out = []
    for x0, y0, x1, y1 in _boxes(gray):
        # drawn frames and soft edges are left out
        m = max(2, round(min(x1 - x0, y1 - y0) * 0.04))
        x0, y0, x1, y1 = x0 + m, y0 + m, x1 - m, y1 - m
        if min(x1 - x0, y1 - y0) < MIN_SIDE - 5:
            continue
        g = gray[y0:y1, x0:x1]
        level = _level(g)
        if level < MIN_LEVEL or _ruled(g):
            continue
        soft = _cv2.GaussianBlur(g, (0, 0), 1.2).astype(np.float32)
        away = (np.abs(soft - level) > BACKGROUND_REACH).astype(np.uint8)
        grow = max(3, round(min(g.shape) * 0.04) | 1)
        away = _cv2.dilate(away, np.ones((grow, grow), np.uint8))
        background = away == 0
        if background.mean() < MIN_BACKGROUND:
            continue
        out.append(Membrane((x0, y0, x1, y1), level, g, background))
    return out


def may_be_blot(doc: Any, fig: Any) -> bool:
    """False for an image that its page presents as another kind of experiment."""
    return (doc.metadata.get("assays") or {}).get(fig.source, "") in ("", "blot")


WIDTH = 320  # of a wide membrane, this much is compared (at HEIGHT)
REACH = 24  # shifts tried between two backgrounds, in pixels at HEIGHT
_PAD = (HEIGHT + 2 * REACH, WIDTH + 2 * REACH)
MIN_SPREAD = 0.12  # grey levels: below this the background holds no texture at all
MIN_OVERLAP = 0.5  # of the smaller background must take part in a comparison
COARSE = (24, 96)  # columns, rows of the coarse copy used to pick candidates


@dataclass
class Texture:
    """A membrane's background at the comparison size: zero mean, unit spread, zeros under bands."""

    values: np.ndarray  # float32, HEIGHT x width
    mask: np.ndarray  # bool: background
    _spectra: tuple | None = None

    def spectra(self) -> tuple:
        if self._spectra is None:
            m = self.mask.astype(np.float32)
            self._spectra = (np.fft.rfft2(self.values, _PAD), np.fft.rfft2(m, _PAD),
                             np.fft.rfft2(self.values ** 2, _PAD), float(m.sum()))
        return self._spectra

    def coarse(self) -> np.ndarray:
        """A small unit vector of the background's broad texture, for picking candidates."""
        m = self.mask.astype(np.float32)
        soft = _cv2.GaussianBlur(self.values, (0, 0), 2.0) / np.maximum(_cv2.GaussianBlur(m, (0, 0), 2.0), 0.05) * m
        v = _cv2.resize(soft, COARSE, interpolation=_cv2.INTER_AREA).ravel()
        n = float(np.linalg.norm(v))
        return (v / n if n > 1e-6 else v).astype(np.float32)


def _without_lines(t: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The texture without what runs along whole rows or columns. Frames, lane edges and compression
    ringing do, and look alike in unrelated images; grain and dust do not."""
    for _ in range(2):
        for axis in (1, 0):
            t = (t - t.sum(axis, keepdims=True) / np.maximum(mask.sum(axis, keepdims=True), 1.0)) * mask
    return t


def texture(m: Membrane) -> Texture | None:
    """The background texture of a membrane; None when there is too little of it to compare."""
    h, w = m.gray.shape
    s = HEIGHT / h
    size = (max(8, round(w * s)), HEIGHT)
    g = _cv2.resize(m.gray.astype(np.float32), size, interpolation=_cv2.INTER_AREA if s < 1 else _cv2.INTER_LINEAR)
    share = _cv2.resize(m.background.astype(np.float32), size, interpolation=_cv2.INTER_AREA)
    g, mask = g[:, :WIDTH], (share[:, :WIDTH] > 0.99).astype(np.float32)
    if mask.mean() < MIN_BACKGROUND:
        return None

    def smooth(sigma: float) -> np.ndarray:
        weight = _cv2.GaussianBlur(mask, (0, 0), sigma)
        return _cv2.GaussianBlur(g * mask, (0, 0), sigma) / np.maximum(weight, 1e-3)

    t = _without_lines((smooth(1.0) - smooth(8.0)) * mask, mask)
    spread = float(np.sqrt((t ** 2).sum() / mask.sum()))
    if spread < MIN_SPREAD:
        return None
    t = np.clip(t / spread, -3, 3) * mask  # dust and scratches must not decide alone
    return Texture(t.astype(np.float32), mask > 0)


@dataclass
class Agreement:
    background: float  # correlation where both show background, at the best small shift
    bands: float  # share of the band area the two have in common there
    moved: float  # share of the membrane where one has a band and the other none, outlines left out

    @property
    def one_picture(self) -> bool:
        """The same bands too. A ladder or a common band can make up most of the dark area, so a
        single band elsewhere is enough for two pictures."""
        return self.bands >= SAME_BANDS and self.moved < MOVED_SHARE


SAME_BANDS = 0.8
MOVED_SHARE = 0.01


def agreement(a: Texture, b: Texture) -> Agreement:
    """How alike two backgrounds are, and how alike the bands on them. The same background under
    different bands is what composed images show."""
    fa, fb = a.spectra(), b.spectra()

    def cross(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        full = np.fft.irfft2(x * np.conj(y), _PAD)
        return np.roll(full, (REACH, REACH), (0, 1))[:2 * REACH + 1, :2 * REACH + 1]

    shared = cross(fa[1], fb[1])
    energy = cross(fa[2], fb[1]) * cross(fa[1], fb[2])
    r = np.where(shared >= MIN_OVERLAP * min(fa[3], fb[3]), cross(fa[0], fb[0]) / np.sqrt(np.maximum(energy, 1.0)), 0.0)
    dy, dx = (int(v) - REACH for v in np.unravel_index(int(np.argmax(r)), r.shape))
    best = float(r.max())
    ya, xa, yb, xb = max(dy, 0), max(dx, 0), max(-dy, 0), max(-dx, 0)
    h = HEIGHT - abs(dy)
    w = min(a.mask.shape[1] - xa, b.mask.shape[1] - xb)
    if w <= 0:
        return Agreement(0.0, 0.0, 1.0)
    ba, bb = ~a.mask[ya:ya + h, xa:xa + w], ~b.mask[yb:yb + h, xb:xb + w]
    union = int((ba | bb).sum())
    moved = _cv2.morphologyEx((ba ^ bb).astype(np.uint8), _cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    return Agreement(best, float((ba & bb).sum() / union) if union else 1.0, float(moved.mean()))


# --- inside one membrane ----------------------------------------------------------------------

FLAT_SIDE = 5  # pixels: a neighbourhood this wide ...
FLAT_RANGE = 1  # ... within this many grey levels holds no noise
MIN_PATCH = 60  # pixels, and ...
MIN_PATCH_SHARE = 0.01  # ... of the membrane, for a noise-free patch to count
SOLID_SIDE = 9  # pixels: compression leaves narrow flat gaps between block edges, paint is wider than this


BORDER = (3, 9)  # pixels: the zone around the patches that is looked at
BORDER_RANGE = 4  # grey levels within a neighbourhood that show clear grain


@dataclass
class FlatPatches:
    share: float  # of the background that is noise-free
    grain: float  # typical noise in the rest of the background, in grey levels
    rest: float  # share of the background that has this grain
    border: float  # share of the zone just around the patches with clear grain: high when they end abruptly
    lighter: float  # share of the grain that is lighter than the membrane's tone: none when the image is clipped
    solid: float  # share of the patches that is at least SOLID_SIDE wide both ways
    boxes: list[tuple[int, int, int, int]]  # the largest patches, in the image


def flat_patches(m: Membrane) -> FlatPatches:
    """Noise-free patches of the background, and the grain of the background beside them. Image
    compression also leaves noise-free areas, but there the grain fades towards them."""
    g = m.gray
    k = np.ones((FLAT_SIDE, FLAT_SIDE), np.uint8)
    spread = _cv2.dilate(g, k).astype(np.int16) - _cv2.erode(g, k)
    flat = ((spread <= FLAT_RANGE) & m.background).astype(np.uint8)
    n, labels, stats, _ = _cv2.connectedComponentsWithStats(flat, connectivity=4)
    need = max(MIN_PATCH, MIN_PATCH_SHARE * g.size)
    keep = sorted((i for i in range(1, n) if stats[i][4] >= need), key=lambda i: -int(stats[i][4]))
    patches = np.isin(labels, keep)
    # halos of bands and frames are not grain
    away = _cv2.erode(m.background.astype(np.uint8), np.ones((9, 9), np.uint8), borderType=_cv2.BORDER_CONSTANT, borderValue=0) > 0
    rest = away & (_cv2.dilate(patches.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0)
    noise = g.astype(np.float32) - _cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2.0)
    grain = 1.4826 * float(np.median(np.abs(noise[rest]))) if int(rest.sum()) > 100 else 0.0
    lighter = float((g[rest] > m.level + 1).mean()) if int(rest.sum()) > 100 else 0.0
    border = 0.0
    if patches.any():
        distance = _cv2.distanceTransform((~patches).astype(np.uint8), _cv2.DIST_L2, 5)
        zone = (distance > BORDER[0]) & (distance <= BORDER[1]) & away
        if int(zone.sum()) > 40:
            border = float((spread[zone] >= BORDER_RANGE).mean())
    wide = _cv2.morphologyEx(patches.astype(np.uint8), _cv2.MORPH_OPEN, np.ones((SOLID_SIDE, SOLID_SIDE), np.uint8))
    solid = float(wide.sum() / max(1, int(patches.sum())))
    x0, y0 = m.box[:2]
    boxes = [(x0 + int(s[0]), y0 + int(s[1]), x0 + int(s[0] + s[2]), y0 + int(s[1] + s[3]))
             for s in (stats[i] for i in keep[:5])]
    return FlatPatches(float(patches.sum() / max(1, int(m.background.sum()))), grain, float(rest.sum() / max(1, int(away.sum()))), border, lighter,
                       solid, boxes)


TILE, STEP = 16, 8  # pixels: the background is searched for copies of tiles this large
CLONE_CORRELATION = 0.85
CLONE_SIDE = 700  # longer side of the copy searched


@dataclass
class Clone:
    first: tuple[int, int, int, int]
    second: tuple[int, int, int, int]
    tiles: int  # neighbouring tiles repeated at the same distance
    similarity: float


def cloned_background(m: Membrane) -> Clone | None:
    """An area of background that appears again elsewhere in the same membrane: the most tiles
    whose copies all lie at one same distance and direction. Copies that overlap what they are
    copied from are a repeating pattern, not a clone."""
    g, bg, s = m.gray.astype(np.float32), m.background.astype(np.uint8), 1.0
    if max(g.shape) > CLONE_SIDE:
        s = CLONE_SIDE / max(g.shape)
        g = _cv2.resize(g, None, fx=s, fy=s, interpolation=_cv2.INTER_AREA)
        bg = _cv2.resize(bg, (g.shape[1], g.shape[0]), interpolation=_cv2.INTER_NEAREST)
    t = _cv2.GaussianBlur(g, (0, 0), 0.8) - _cv2.GaussianBlur(g, (0, 0), 6.0)
    h, w = t.shape
    if min(h, w) < TILE + 8 or not bg.any():
        return None
    whole = _cv2.boxFilter(bg.astype(np.float32), -1, (TILE, TILE), anchor=(0, 0), borderType=_cv2.BORDER_CONSTANT) > 0.999
    floor = max(0.6, 0.5 * float(t[bg > 0].std()))  # flat tiles match anything
    shifts: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
    for y in range(0, h - TILE, STEP):
        for x in range(0, w - TILE, STEP):
            tile = t[y:y + TILE, x:x + TILE]
            if not whole[y, x] or float(tile.std()) < floor:
                continue
            r = _cv2.matchTemplate(t, tile, _cv2.TM_CCOEFF_NORMED)
            r[~whole[:r.shape[0], :r.shape[1]]] = 0
            r[max(0, y - 10):y + 11, max(0, x - 10):x + 11] = 0  # the tile itself
            best = float(r.max())
            if best >= CLONE_CORRELATION:
                yy, xx = np.unravel_index(int(np.argmax(r)), r.shape)
                shifts.setdefault((int(yy) - y, int(xx) - x), []).append((y, x, best))
    def apart(shift: tuple[int, int], found: list[tuple[int, int, float]]) -> bool:
        tall = max(q[0] for q in found) - min(q[0] for q in found) + TILE
        wide = max(q[1] for q in found) - min(q[1] for q in found) + TILE
        return abs(shift[0]) >= tall or abs(shift[1]) >= wide

    shifts = {k: v for k, v in shifts.items() if apart(k, v)}
    if not shifts:
        return None
    (dy, dx), tiles = max(shifts.items(), key=lambda kv: len(kv[1]))
    ys, xs = [q[0] for q in tiles], [q[1] for q in tiles]
    x0, y0 = m.box[:2]

    def box(oy: int, ox: int) -> tuple[int, int, int, int]:
        return (x0 + round((min(xs) + ox) / s), y0 + round((min(ys) + oy) / s),
                x0 + round((max(xs) + ox + TILE) / s), y0 + round((max(ys) + oy + TILE) / s))

    return Clone(box(0, 0), box(dy, dx), len(tiles), float(np.mean([q[2] for q in tiles])))
