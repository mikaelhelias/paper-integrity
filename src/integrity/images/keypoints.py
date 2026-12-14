# SPDX-License-Identifier: AGPL-3.0-or-later
"""Keypoint matching between image panels: panels that show the same image only in part (a
crop, a zoomed view, an overlapping field), also rotated or mirrored.

SIFT keypoints of every panel, and of every panel mirrored, are matched against all panels at
once; pairs of panels with enough matches get a rotation-scale-shift transform by RANSAC.
`verify_pair` matches two candidate panels alone, with many more keypoints and a stricter bar.
Needs OpenCV (the `images` extra); without it, `find_overlaps` returns nothing."""
from __future__ import annotations

import importlib
import math
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import numpy as np

cv2: Any
try:
    cv2 = importlib.import_module("cv2")
    cv2.setNumThreads(1)  # set once at import, never mutated concurrently from worker threads
except ImportError:  # optional dependency
    cv2 = None

AVAILABLE = cv2 is not None
MAX_SIDE = 320  # panels are matched at this size at most
MAX_KEYPOINTS = 250
NEIGHBOURS = 6
RATIO = 0.75  # nearest match against the next one in the same panel
MIN_MATCHES = 12
MIN_INLIERS = 12
REPROJECTION = 3.0  # pixels, at matching size
MIN_COVERAGE = 0.05  # share of each panel the matched points span
MIN_MAX_COVERAGE = 0.15  # share of at least one of the two
SCALES = (0.2, 5.0)
MAX_STRETCH = 1.12  # uneven scaling (width against height) that a resized copy may have
MIN_SHARED_SIDE = 24  # pixels of the grey copy: the shared part must be image-sized
MIN_SHARED_AREA = 3000

# Exact OpenCV SIFT 4x4x8 descriptor permutation under horizontal mirroring (x -> W - 1 - x):
# spatial row axis reverses (r -> 3 - r) and relative orientation bin reverses (b -> (-b) % 8).
_MIRROR_PERM = np.array(
    [((3 - r) * 4 + c) * 8 + ((-b) % 8) for r in range(4) for c in range(4) for b in range(8)],
    dtype=np.intp,
)


def _mirror_sift(pts: np.ndarray, des: np.ndarray | None, width: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Derive horizontally mirrored SIFT keypoints & descriptors without running SIFT a second time."""
    if len(pts):
        mpts = pts.copy()
        mpts[:, 0] = (width - 1.0) - mpts[:, 0]
    else:
        mpts = pts
    mdes = np.ascontiguousarray(des[:, _MIRROR_PERM]) if des is not None and len(des) else des
    return mpts, mdes


@dataclass
class Overlap:
    i: int
    j: int
    mirrored: bool  # panel i matches panel j mirrored
    angle: float  # degrees, image coordinates (clockwise as seen)
    scale: float  # size in panel i / size in panel j
    inliers: int
    box_i: tuple[int, int, int, int]  # extent of the matched points in each panel
    box_j: tuple[int, int, int, int]
    coverage_i: float
    coverage_j: float
    matrix: np.ndarray  # 2x3, panel j -> panel i (panel i mirrored when `mirrored`)
    method: str = "keypoints"  # how the pair was found: keypoints, or learned features (`verify_pair` candidates)
    stretched: np.ndarray | None = None  # the same transform with uneven scaling allowed, where one fits

    @property
    def turn(self) -> int:
        """Index into the eight orientations of panel j (as `duplication._variants`)."""
        if self.mirrored:
            return 4 + round(self.angle / 90) % 4
        return round(-self.angle / 90) % 4


MIN_SIDE = 192  # smaller panels (low-resolution figures) are enlarged: too few keypoints otherwise
MAX_ENLARGE = 4.0


def _prepare(panel: np.ndarray) -> tuple[np.ndarray, float]:
    longest = max(panel.shape)
    s = min(MAX_SIDE / longest, max(1.0, min(MAX_ENLARGE, MIN_SIDE / longest)))
    img = np.clip(panel, 0, 255).astype(np.uint8)
    if s != 1:
        img = cv2.resize(img, (max(1, round(panel.shape[1] * s)), max(1, round(panel.shape[0] * s))),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return np.ascontiguousarray(img), s


@dataclass(frozen=True)
class PanelFeatures:
    """Cached SIFT keypoints & compact uint8 descriptors for one panel (original + mirrored)."""

    shape: tuple[int, int]
    scale: float
    pts: np.ndarray  # (K, 2) float32
    des_u8: np.ndarray | None  # (K, 128) uint8 (OpenCV SIFT descriptors are integer-valued in [0, 255])
    mpts: np.ndarray  # (K, 2) float32
    mdes_u8: np.ndarray | None  # (K, 128) uint8


def extract_features(panel: np.ndarray, *, mirror: bool = True) -> PanelFeatures:
    """Compute SIFT keypoints and (optionally) mirrored descriptors once for a panel."""
    shape = (int(panel.shape[0]), int(panel.shape[1]))
    empty = np.zeros((0, 2), np.float32)
    if cv2 is None:
        return PanelFeatures(shape, 1.0, empty, None, empty, None)
    img, s = _prepare(panel)
    sift = cv2.SIFT_create(nfeatures=MAX_KEYPOINTS)
    kp, des = sift.detectAndCompute(img, None)
    pts = np.asarray([k.pt for k in kp], dtype=np.float32) if kp else empty
    des_u8 = np.clip(np.rint(des), 0, 255).astype(np.uint8) if des is not None and len(des) else None
    if mirror:
        mpts, mdes = _mirror_sift(pts, des, img.shape[1])
        mdes_u8 = np.clip(np.rint(mdes), 0, 255).astype(np.uint8) if mdes is not None and len(mdes) else None
    else:
        mpts, mdes_u8 = empty, None
    return PanelFeatures(shape, s, pts, des_u8, mpts, mdes_u8)


def match_features(fa: PanelFeatures, fb: PanelFeatures, *, min_inliers: int = MIN_INLIERS) -> list[Overlap]:
    """Exact two-panel keypoint overlap matching from precomputed `PanelFeatures` via BFMatcher."""
    if cv2 is None or fa.des_u8 is None or fb.des_u8 is None:
        return []
    if len(fa.pts) < min_inliers or len(fb.pts) < min_inliers:
        return []
    db = fb.des_u8.astype(np.float32)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    dummy_shapes = (np.empty(fa.shape, dtype=np.uint8), np.empty(fb.shape, dtype=np.uint8))
    out: list[Overlap] = []
    for mirrored, q_pts, q_des_u8 in ((False, fa.pts, fa.des_u8), (True, fa.mpts, fa.mdes_u8)):
        if q_des_u8 is None or len(q_pts) < min_inliers:
            continue
        knn = matcher.knnMatch(q_des_u8.astype(np.float32), db, k=2)
        pairs = [(m.queryIdx, m.trainIdx) for x in knn if len(x) == 2 for m, n in (x,) if m.distance < RATIO * n.distance]
        if len(pairs) < min_inliers:
            continue
        pi = q_pts[[a for a, _ in pairs]] / fa.scale
        pj = fb.pts[[b for _, b in pairs]] / fb.scale
        for _ in range(MODELS):
            if len(pi) < min_inliers:
                break
            matrix, inl = cv2.estimateAffinePartial2D(
                pj, pi, method=cv2.RANSAC, ransacReprojThreshold=REPROJECTION / fa.scale,
            )
            if matrix is None or int(inl.sum()) < min_inliers:
                break
            keep = inl.ravel().astype(bool)
            ov = _overlap(0, 1, mirrored, matrix, pi[keep], pj[keep], dummy_shapes)
            if ov:
                out.append(ov)
            pi, pj = pi[~keep], pj[~keep]
    return out


def find_overlaps(panels: list[np.ndarray], skip: Collection[tuple[int, int]] = frozenset(),
                  cache: dict | None = None) -> list[Overlap]:
    """Candidate transforms for pairs (i < j) of panels that share image content, possibly
    several per pair; pairs in `skip` are left out. `cache` keeps keypoints between calls."""
    if cv2 is None or len(panels) < 2:
        return []
    sift = cv2.SIFT_create(nfeatures=MAX_KEYPOINTS)
    cache = {} if cache is None else cache
    scales: list[float] = []
    points: list[np.ndarray] = []
    mirror_points: list[np.ndarray] = []
    train: list[np.ndarray] = []
    owners: list[np.ndarray] = []
    queries: list[np.ndarray] = []
    query_info: list[tuple[int, bool, int]] = []
    first_of: dict[int, int] = {}  # where each panel's keypoints start in the joint list
    train_offset = 0
    n_panels = len(panels)
    for n, panel in enumerate(panels):
        img, s = _prepare(panel)
        scales.append(s)
        key = (img.shape, hash(img.tobytes()))
        if key not in cache:
            kp, des = sift.detectAndCompute(img, None)
            pts = np.asarray([k.pt for k in kp], dtype=np.float32) if kp else np.zeros((0, 2), np.float32)
            mpts, mdes = _mirror_sift(pts, des, img.shape[1])
            cache[key] = ((pts, des), (mpts, mdes))
        (pts, des), (mpts, mdes) = cache[key]
        points.append(pts)
        mirror_points.append(mpts)
        if des is not None and len(des):
            first_of[n] = train_offset
            train_offset += len(des)
            train.append(des)
            owners.append(np.full(len(des), n))
            # Last panel (n == n_panels - 1) has no j > i, so querying it would discard 100% of matches.
            if n < n_panels - 1:
                queries.append(des)
                query_info.extend((n, False, k) for k in range(len(des)))
                if mdes is not None and len(mdes):
                    queries.append(mdes)
                    query_info.extend((n, True, k) for k in range(len(mdes)))
    if len(train) < 2 or not queries:
        return []
    train_des = np.vstack(train)
    owner = np.concatenate(owners)
    cv2.setRNGSeed(0)  # the search trees are built at random: the same panels must give the same matches
    flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 32})
    knn = flann.knnMatch(np.vstack(queries), train_des, k=min(NEIGHBOURS, len(train_des)))

    groups: dict[tuple[int, int, bool], list[tuple[int, int]]] = {}
    for (i, mirrored, qk), found in zip(query_info, knn):
        others = [m for m in found if owner[m.trainIdx] != i]
        if not others:
            continue
        best = others[0]
        j = int(owner[best.trainIdx])
        if j < i or (min(i, j), max(i, j)) in skip:
            continue
        second = next((m.distance for m in others[1:] if owner[m.trainIdx] == j), None)
        if second is None:
            if found[-1] is best:
                continue
            second = found[-1].distance
        if best.distance < RATIO * second:
            groups.setdefault((i, j, mirrored), []).append((qk, best.trainIdx - first_of[j]))

    out: list[Overlap] = []
    for (i, j, mirrored), pairs in groups.items():
        if len(pairs) < MIN_MATCHES:
            continue
        src = mirror_points[i] if mirrored else points[i]
        pi = np.asarray([src[a] for a, _ in pairs], dtype=np.float32) / scales[i]
        pj = np.asarray([points[j][b] for _, b in pairs], dtype=np.float32) / scales[j]
        # Several transforms per pair: a shared label or scale bar must not hide the image itself.
        for _ in range(MODELS):
            if len(pi) < MIN_MATCHES:
                break
            matrix, inl = cv2.estimateAffinePartial2D(pj, pi, method=cv2.RANSAC,
                                                      ransacReprojThreshold=REPROJECTION / scales[i])
            if matrix is None or int(inl.sum()) < MIN_INLIERS:
                break
            keep = inl.ravel().astype(bool)
            ov = _overlap(i, j, mirrored, matrix, pi[keep], pj[keep], panels)
            if ov:
                ov.stretched = _stretched(pi, pj, matrix, REPROJECTION / scales[i])
                out.append(ov)
            pi, pj = pi[~keep], pj[~keep]
    return out


MODELS = 3
GRID = 8  # coverage: share of the cells of a GRID x GRID raster that hold matched points


def _stretched(pi: np.ndarray, pj: np.ndarray, matrix: np.ndarray, reach: float) -> np.ndarray | None:
    """The transform fitted again with uneven scaling allowed, from the points that lie near where
    the even one puts them. A copy saved at another width-to-height ratio drifts off the even fit
    towards the edges. None when the result is more than a slightly stretched copy."""
    near = np.linalg.norm(pj @ matrix[:, :2].T + matrix[:, 2] - pi, axis=1) <= 4 * reach
    if int(near.sum()) < MIN_INLIERS:
        return None
    fit, inl = cv2.estimateAffine2D(pj[near], pi[near], method=cv2.RANSAC, ransacReprojThreshold=reach)
    if fit is None or int(inl.sum()) < MIN_INLIERS:
        return None
    long, short = np.linalg.svd(fit[:, :2], compute_uv=False)
    return fit if short > 0 and long / short <= MAX_STRETCH else None


def _overlap(i, j, mirrored, matrix, pi, pj, panels) -> Overlap | None:
    scale = math.hypot(matrix[0, 0], matrix[1, 0])
    if not SCALES[0] <= scale <= SCALES[1]:
        return None
    box_i, cov_i = _extent(pi, panels[i].shape)
    box_j, cov_j = _extent(pj, panels[j].shape)
    if min(cov_i, cov_j) < MIN_COVERAGE or max(cov_i, cov_j) < MIN_MAX_COVERAGE:
        return None
    for x0, y0, x1, y1 in (box_i, box_j):  # a line of text or a thin bar is not an image
        if min(x1 - x0, y1 - y0) < MIN_SHARED_SIDE or (x1 - x0) * (y1 - y0) < MIN_SHARED_AREA:
            return None
    if mirrored:  # back to the unmirrored panel
        w = panels[i].shape[1]
        box_i = (w - box_i[2], box_i[1], w - box_i[0], box_i[3])
    angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    return Overlap(i, j, mirrored, angle, scale, len(pi), box_i, box_j, cov_i, cov_j, matrix)


def _extent(pts: np.ndarray, shape) -> tuple[tuple[int, int, int, int], float]:
    """Box around the points, and the share of the panel they occupy (grid cells, so that a few
    points far apart do not count as a large area)."""
    h, w = shape[:2]
    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int) + 1
    box = (int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1)))
    cx = np.clip((pts[:, 0] * GRID / w).astype(int), 0, GRID - 1)
    cy = np.clip((pts[:, 1] * GRID / h).astype(int), 0, GRID - 1)
    return box, len(set(zip(cx.tolist(), cy.tolist()))) / GRID**2


PAIR_KEYPOINTS = 2000  # one pair at a time can afford many keypoints
PAIR_MIN_SIDE = 400  # pixels: smaller panels are enlarged before matching
PAIR_MAX_SIDE = 1200  # cap longest side so extreme aspect-ratio strips do not blow up memory/CPU
PAIR_MIN_INLIERS = 50
PAIR_SAMPLE_COVERAGE = 0.03  # share of each panel the inliers must reach


def verify_pair(a: np.ndarray, b: np.ndarray) -> Overlap | None:
    """The transform that brings panel b onto panel a (as is or mirrored), found by matching the
    two panels alone with many keypoints; None unless PAIR_MIN_INLIERS points agree and they
    spread over both panels. For candidate pairs from learned features: one strict test per pair."""
    if cv2 is None:
        return None

    def prep(p):
        short, longest = max(1, min(p.shape)), max(1, max(p.shape))
        s = min(MAX_ENLARGE, PAIR_MAX_SIDE / longest, max(1.0, PAIR_MIN_SIDE / short))
        if longest > PAIR_MAX_SIDE:
            s = PAIR_MAX_SIDE / longest
        img = np.clip(p, 0, 255).astype(np.uint8)
        if s != 1.0:
            img = cv2.resize(img, (max(1, round(p.shape[1] * s)), max(1, round(p.shape[0] * s))),
                             interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC)
        return np.ascontiguousarray(img), s

    sift = cv2.SIFT_create(nfeatures=PAIR_KEYPOINTS)
    ia, sa = prep(a)
    ib, sb = prep(b)
    kb, db = sift.detectAndCompute(ib, None)
    if db is None or len(kb) < PAIR_MIN_INLIERS:
        return None
    ka, da_raw = sift.detectAndCompute(ia, None)
    if da_raw is None or len(ka) < PAIR_MIN_INLIERS:
        return None
    pts_a = np.asarray([k.pt for k in ka], dtype=np.float32)
    pts_b = np.asarray([k.pt for k in kb], dtype=np.float32)
    mpts_a, mda = _mirror_sift(pts_a, da_raw, ia.shape[1])
    best = None
    matcher = cv2.BFMatcher()
    for mirrored, q_pts, da in ((False, pts_a, da_raw), (True, mpts_a, mda)):
        if da is None or len(q_pts) < PAIR_MIN_INLIERS:
            continue
        pairs = matcher.knnMatch(da, db, k=2)
        good = [m for m, n in (x for x in pairs if len(x) == 2) if m.distance < RATIO * n.distance]
        if len(good) < PAIR_MIN_INLIERS:
            continue
        pi = q_pts[[m.queryIdx for m in good]] / sa
        pj = pts_b[[m.trainIdx for m in good]] / sb
        matrix, inl = cv2.estimateAffinePartial2D(pj, pi, method=cv2.RANSAC, ransacReprojThreshold=REPROJECTION / sa)
        if matrix is None:
            continue
        keep = inl.ravel().astype(bool)
        n = int(keep.sum())
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        if n < PAIR_MIN_INLIERS or not SCALES[0] <= scale <= SCALES[1] or (best and n <= best.inliers):
            continue
        box_i, cov_i = _extent(pi[keep], a.shape)
        box_j, cov_j = _extent(pj[keep], b.shape)
        if min(cov_i, cov_j) < PAIR_SAMPLE_COVERAGE:
            continue
        if mirrored:  # back to the unmirrored panel
            w = a.shape[1]
            box_i = (w - box_i[2], box_i[1], w - box_i[0], box_i[3])
        angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
        best = Overlap(0, 1, mirrored, angle, scale, n, box_i, box_j, cov_i, cov_j, matrix)
    return best


def overlap_correlation(a: np.ndarray, b: np.ndarray, ov: Overlap) -> float:
    """Correlation of panel a with panel b brought into its frame, over the shared area."""
    target = np.ascontiguousarray(a[:, ::-1] if ov.mirrored else a, dtype=np.float32)
    h, w = target.shape
    warped = cv2.warpAffine(np.ascontiguousarray(b, dtype=np.float32), ov.matrix, (w, h), flags=cv2.INTER_LINEAR)
    inside = cv2.warpAffine(np.ones(b.shape, np.float32), ov.matrix, (w, h)) > 0.99
    if inside.sum() < 64:
        return 0.0
    x, y = target[inside], warped[inside]
    x, y = x - x.mean(), y - y.mean()
    denom = math.sqrt(float((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / denom) if denom else 0.0
