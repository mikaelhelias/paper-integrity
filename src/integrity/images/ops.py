# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared low-level image operations used across duplication, strips, retouch, and panelindex."""
from __future__ import annotations

import numpy as np

TRANSFORMS = (
    "identical",
    "rotated 90°",
    "rotated 180°",
    "rotated 270°",
    "mirrored",
    "mirrored and rotated 90°",
    "mirrored and rotated 180°",
    "mirrored and rotated 270°",
)


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    m = np.cos(np.pi * (2 * np.arange(n)[None, :] + 1) * k / (2 * n)) * np.sqrt(2 / n)
    m[0] /= np.sqrt(2)
    return m


_DCT = _dct_matrix(32)
_BITS = (1 << np.arange(63, dtype=np.uint64)).astype(np.uint64)


def variants(a: np.ndarray) -> list[np.ndarray]:
    """The eight dihedral orientations of an image array."""
    m = np.fliplr(a)
    return [a, np.rot90(a, 1), np.rot90(a, 2), np.rot90(a, 3), m, np.rot90(m, 1), np.rot90(m, 2), np.rot90(m, 3)]


def phash(a32: np.ndarray) -> np.uint64:
    """63-bit perceptual DCT hash of a 32x32 grey image."""
    c = _DCT @ a32 @ _DCT.T
    low = c[:8, :8].flatten()[1:]
    return np.uint64(np.sum(_BITS[low > np.median(low)]))


def segments(gaps: np.ndarray, min_gap: int) -> list[tuple[int, int]]:
    """Content runs separated by background runs of at least `min_gap`."""
    n = len(gaps)
    if n == 0:
        return []
    g = np.asarray(gaps, dtype=np.bool_)
    if not g.any():
        return [(0, n)]
    if g.all():
        return []
    padded = np.empty(n + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = g
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    long_gaps = (ends - starts) >= min_gap
    starts = starts[long_gaps]
    ends = ends[long_gaps]
    out: list[tuple[int, int]] = []
    cur = 0
    for s, e in zip(starts.tolist(), ends.tolist()):
        if s > cur:
            out.append((cur, s))
        cur = e
    if n > cur:
        out.append((cur, n))
    return out


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised zero-mean correlation of two equal-shape arrays."""
    af = np.asarray(a, dtype=np.float32)
    bf = np.asarray(b, dtype=np.float32)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = float(np.sqrt(float((af * af).sum()) * float((bf * bf).sum())))
    return float((af * bf).sum() / denom) if denom else 0.0


def box_blur3(arr: np.ndarray) -> np.ndarray:
    """3x3 box blur with edge padding."""
    p = np.pad(arr, 1, mode="edge")
    h, w = arr.shape
    return (
        p[0:h, 0:w] + p[0:h, 1:w + 1] + p[0:h, 2:w + 2]
        + p[1:h + 1, 0:w] + p[1:h + 1, 1:w + 1] + p[1:h + 1, 2:w + 2]
        + p[2:h + 2, 0:w] + p[2:h + 2, 1:w + 1] + p[2:h + 2, 2:w + 2]
    ) / 9.0
