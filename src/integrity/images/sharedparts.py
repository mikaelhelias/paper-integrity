# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pictures of a collection that share a part: another crop, an enlarged detail, a turned, mirrored
or unevenly stretched copy of one photograph.

`panelindex` compares whole panels and misses these, since two crops of one photograph do not look
alike as a whole. Here the pictures themselves are compared by their keypoints. All keypoints are
searched at once; two pictures with enough of them in common are laid on each other (uneven
scaling allowed) and must agree in fine detail. Places where two copies of one photograph show
different content are kept: cells or bands that only one of the copies has were added or removed.

Pictures of one page are compared by `within`. The search over a collection runs once for all new
pictures, at the end of a run, and its results are stored with the matches of `panelindex`."""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..model import Document, Location
from . import panel_types
from .keypoints import _MIRROR_PERM, cv2
from .ops import TRANSFORMS
from .panelindex import INVERSE, _decode

METHOD = "shared part"
SIDES = (400, 1000)  # pixels: pictures are searched with their longer side within these bounds ...
KEYPOINTS = (500, 1000)  # ... and with this many keypoints, by size
STORED_SIDE = 1000
MIN_SIDE = 60
MAX_PARTS = 30  # panels of one figure
MAX_PAGE = 0.22  # share of empty page in a photograph ...
MAX_PAGE_STAINED = 0.45  # ... and in one said to show stained tissue or cells, where the background can be as bright
QUALITY = 90
NEIGHBOURS = 12  # per keypoint; the last one gives the distance that chance matches have
CHANCE = 0.8  # a match must be this much closer than that
MIN_VOTES = 16  # keypoints in common for a pair to be laid on each other
MAX_PARTNERS = 60  # per picture, those with most keypoints in common
BLOCK = 1_000_000  # keypoints searched at once
QUICK_INLIERS = 12  # of the keypoints in common, those that fit one position: below, the pair is dropped
QUICK_SHARE = 0.4
QUICK_REACH = 4.0  # pixels
WHOLE = 0.93  # shared share of both pictures from which they are copies of one whole picture

PAIR_SIDE = 1000  # pixels: size at which two pictures are laid on each other
PAIR_ENLARGE = 3.0
PAIR_KEYPOINTS = 3000
RATIO = 0.75
REPROJECTION = 5.0
MIN_INLIERS = 30
MIN_INLIER_SHARE = 0.5
MAX_STRETCH = 1.6  # width against height
SCALES = (0.15, 6.0)
FINE, BROAD = 3.0, 20.0  # pixels: detail between these sizes is compared ...
WINDOW = 12.0  # ... within a neighbourhood of this size
ACTIVE = 40.0  # variance of the detail from which a place says anything
MIN_AREA = 0.02  # of the smaller picture: the part that says something must be at least this large
AGREE = 0.6  # agreement of a place that is the same in both
MIN_AGREEING = 0.6  # share of the shared part that must agree
MIN_MEDIAN = 0.75
DIFFER = 0.35  # agreement below which a place shows something else
MIN_CHANGE = 2500  # pixels at the comparison size
STRETCHED = 1.05  # from here on the stretch is mentioned
SURE = 0.85  # changed places are reported only for pairs this alike elsewhere


Box = tuple[int, int, int, int]  # in thousandths of the picture's width and height


@dataclass
class Picture:
    location: dict[str, Any]
    jpeg: bytes
    position: int  # among the pictures of its document


@dataclass
class Shared:
    """Two pictures laid on each other: b fitted onto a."""
    mirrored: bool
    angle: float
    scale: float  # size in a / size in b
    stretch: float
    inliers: int
    agreement: float
    areas: tuple[float, float]  # the shared part, as a share of a and of b
    changes: list[tuple[Box, Box]] = field(default_factory=list)  # places that differ, in a and in b

    @property
    def whole(self) -> bool:
        return min(self.areas) >= WHOLE

    @property
    def turn(self) -> int:
        if self.mirrored:
            return 4 + round(self.angle / 90) % 4
        return round(-self.angle / 90) % 4


def encode(gray: np.ndarray) -> bytes:
    s = min(1.0, STORED_SIDE / max(gray.shape))
    if s < 1:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes()


def pictures(doc: Document) -> list[Picture]:
    """The photographs of a saved page or image file, as they are kept for comparison: each panel of
    a composite figure, or the whole picture. Blots have their own checks: two of them may share no
    more than a printed size scale."""
    from ..detectors import duplication as D

    if cv2 is None:
        return []
    assays = doc.metadata.get("assays") or {}
    out = []
    for n, fig in enumerate(doc.figures):
        if fig.gray is None or assays.get(fig.source) == "blot":
            continue
        limit = MAX_PAGE_STAINED if assays.get(fig.source) == "microscopy" else MAX_PAGE
        level = D._background(fig.gray)
        parts = [fig.gray[y0:y1, x0:x1] for x0, y0, x1, y1 in D._panels(fig.gray)]
        parts = [p for p in parts if D._photographic(p, level) and not D._drawn(p)]
        if len(parts) < 2 or sum(p.size for p in parts) < 0.5 * fig.gray.size:
            parts = [fig.gray]
        parts = [p for p in parts if not panel_types.is_drawn(p)]  # charts, tables, schematics and text
        for k, part in enumerate(parts[:MAX_PARTS]):
            if min(part.shape) >= MIN_SIDE and _page_share(part) <= limit:
                out.append(Picture({"source": fig.source, "section": "figure"}, encode(part), n * MAX_PARTS + k))
    return out


def _page_share(gray: np.ndarray) -> float:
    """Share of a picture that is empty page: light and without any variation. Charts and drawings
    consist of it, photographs do not."""
    s = min(1.0, SIDES[0] / max(gray.shape))
    g = (cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray).astype(np.float32)
    return float(((np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5)) < 1.5) & (g > 225)).mean())

def _search_features(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Keypoints, their descriptors, and the width they refer to."""
    longest = max(gray.shape)
    s = SIDES[0] / longest if longest < SIDES[0] else min(1.0, SIDES[1] / longest)
    if s != 1:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    n = int(np.interp(longest * s, SIDES, KEYPOINTS))
    kp, des = cv2.SIFT_create(n).detectAndCompute(gray, None)
    if des is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8), gray.shape[1]
    return (np.array([k.pt for k in kp], np.float32).reshape(-1, 2),
            np.clip(np.rint(des), 0, 255).astype(np.uint8), gray.shape[1])


def _one_position(first, second, mirrored: bool) -> bool:
    """Whether enough of the keypoints two pictures have in common fit one position."""
    (pa, da, w), (pb, db, _) = first, second
    if mirrored:
        pa, da = np.column_stack([w - 1 - pa[:, 0], pa[:, 1]]).astype(np.float32), da[:, _MIRROR_PERM]
    near = cv2.BFMatcher().knnMatch(np.ascontiguousarray(db, np.float32), np.ascontiguousarray(da, np.float32), k=2)
    good = [m for m, n in (p for p in near if len(p) == 2) if m.distance < CHANCE * n.distance]
    if len(good) < QUICK_INLIERS:
        return False
    cv2.setRNGSeed(0)
    fit, inl = cv2.estimateAffine2D(pb[[m.queryIdx for m in good]], pa[[m.trainIdx for m in good]],
                                    ransacReprojThreshold=QUICK_REACH, maxIters=1000)
    return fit is not None and int(inl.sum()) >= max(QUICK_INLIERS, QUICK_SHARE * len(good))


def candidates(grays: list[np.ndarray], new: set[int] | None = None) -> list[tuple[int, int, bool, int]]:
    """Pairs (i < j) with keypoints in common: i, j, whether one is mirrored, and how many. With
    `new`, only pairs that include one of these."""
    features = [_search_features(g) for g in grays]
    des = [f[1] for f in features]
    votes: Counter[tuple[int, int, bool]] = Counter()
    start = 0
    while start < len(des):
        stop, size = start, 0
        while stop < len(des) and (size == 0 or size + len(des[stop]) <= BLOCK):
            size += len(des[stop])
            stop += 1
        _vote(des, start, stop, new, votes)
        start = stop
    partners: dict[int, int] = {}
    out = []
    for (i, j, mirrored), n in votes.most_common():
        if n < MIN_VOTES:
            break
        if max(partners.get(i, 0), partners.get(j, 0)) >= MAX_PARTNERS:
            continue
        if _one_position(features[i], features[j], mirrored):
            partners[i], partners[j] = partners.get(i, 0) + 1, partners.get(j, 0) + 1
            out.append((i, j, mirrored, n))
    return out


def _vote(des: list[np.ndarray], start: int, stop: int, new: set[int] | None, votes: Counter) -> None:
    train = np.vstack(des[start:stop]).astype(np.float32)
    if len(train) <= NEIGHBOURS:
        return
    owner = np.concatenate([np.full(len(des[n]), n) for n in range(start, stop)])
    cv2.setRNGSeed(0)  # the search trees are built at random: the same pictures must give the same pairs
    flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 48})
    flann.add([train])
    flann.train()
    for me, own in enumerate(des):
        if not len(own) or (new is not None and me not in new):
            continue
        for mirrored in (False, True):
            query = own[:, _MIRROR_PERM] if mirrored else own
            found: Counter[int] = Counter()
            for near in flann.knnMatch(np.ascontiguousarray(query, dtype=np.float32), k=NEIGHBOURS):
                limit = CHANCE * near[-1].distance
                found.update({int(owner[m.trainIdx]) for m in near[:-1] if m.distance < limit})
            for other, n in found.items():
                if other == me:
                    continue
                key = (min(me, other), max(me, other), mirrored)
                votes[key] = max(votes[key], n)


class Matcher:
    """Lays pairs of pictures on each other; keeps the keypoints of recently used pictures."""

    KEEP = 300

    def __init__(self, load) -> None:
        self._load = load
        self._features: dict[int, tuple] = {}

    def _get(self, n: int):
        if n not in self._features:
            gray = self._load(n)
            s = min(PAIR_ENLARGE, PAIR_SIDE / max(gray.shape))
            if s != 1:
                gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            kp, des = cv2.SIFT_create(PAIR_KEYPOINTS, contrastThreshold=0.02).detectAndCompute(gray, None)
            while len(self._features) >= self.KEEP:
                self._features.pop(next(iter(self._features)))
            self._features[n] = (gray, np.array([k.pt for k in kp], np.float32).reshape(-1, 2), des)
        return self._features[n]

    def compare(self, i: int, j: int, mirrored: bool) -> Shared | None:
        return lay_on(self._get(i), self._get(j), mirrored)


def lay_on(first, second, mirrored: bool) -> Shared | None:
    (a, pa, da), (b, pb, db) = first, second
    if da is None or db is None or min(len(pa), len(pb)) < MIN_INLIERS:
        return None
    h, w = a.shape
    if mirrored:
        a = np.ascontiguousarray(a[:, ::-1])
        pa = np.column_stack([w - 1 - pa[:, 0], pa[:, 1]]).astype(np.float32)
        da = np.ascontiguousarray(da[:, _MIRROR_PERM])
    good = [m for m, n in (p for p in cv2.BFMatcher().knnMatch(db, da, k=2) if len(p) == 2) if m.distance < RATIO * n.distance]
    if len(good) < MIN_INLIERS:
        return None
    cv2.setRNGSeed(0)
    matrix, inl = cv2.estimateAffine2D(pb[[m.queryIdx for m in good]], pa[[m.trainIdx for m in good]],
                                       ransacReprojThreshold=REPROJECTION, maxIters=5000, confidence=0.999)
    if matrix is None:
        return None
    inliers = int(inl.sum())
    long, short = np.linalg.svd(matrix[:, :2], compute_uv=False)
    if inliers < MIN_INLIERS or inliers < MIN_INLIER_SHARE * len(good) or short <= 0 or long / short > MAX_STRETCH:
        return None
    scale = math.sqrt(long * short)
    if not SCALES[0] <= scale <= SCALES[1] or np.linalg.det(matrix[:, :2]) <= 0:
        return None
    laid = cv2.warpAffine(b, matrix, (w, h), flags=cv2.INTER_AREA)
    inside = cv2.warpAffine(np.full(b.shape, 255, np.uint8), matrix, (w, h)) > 250
    smaller = min(a.size, b.size * scale * scale)
    agreement, active = _agreement(a, laid, inside)
    if active.sum() < MIN_AREA * smaller:
        return None
    values = agreement[active]
    if float(np.median(values)) < MIN_MEDIAN or float((values > AGREE).mean()) < MIN_AGREEING:
        return None
    out = Shared(mirrored, math.degrees(math.atan2(matrix[1, 0] - matrix[0, 1], matrix[0, 0] + matrix[1, 1])), scale,
                 long / short, inliers, float(np.median(values)),
                 (float(inside.sum() / a.size), float(inside.sum() / (b.size * scale * scale))))
    if out.agreement >= SURE:
        back = cv2.invertAffineTransform(matrix)
        for x0, y0, x1, y1 in _changes(agreement, active):
            corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ back[:, :2].T + back[:, 2]
            (left, top), (right, bottom) = corners.min(axis=0), corners.max(axis=0)
            theirs = _box(left, top, right, bottom, b.shape)
            if mirrored:
                x0, x1 = w - x1, w - x0
            out.changes.append((_box(x0, y0, x1, y1, a.shape), theirs))
    return out


def _box(x0: float, y0: float, x1: float, y1: float, shape: tuple[int, ...]) -> Box:
    h, w = shape
    x0, y0, x1, y1 = (int(round(1000 * min(1.0, max(0.0, v)))) for v in (x0 / w, y0 / h, x1 / w, y1 / h))
    return x0, y0, x1, y1


def _agreement(a: np.ndarray, b: np.ndarray, inside: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How well the detail of two pictures agrees around every pixel, and where there is any. Only
    what lies in the shared part counts, so that nothing beyond its edge shows up as a difference."""
    part = inside.astype(np.float32)

    def blur(v, size):
        return cv2.GaussianBlur(v * part, (0, 0), size) / np.maximum(cv2.GaussianBlur(part, (0, 0), size), 1e-3)

    def detail(gray):
        g = blur(gray.astype(np.float32), FINE)
        return g - blur(g, BROAD)

    x, y = detail(a), detail(b)
    xx, yy = blur(x * x, WINDOW), blur(y * y, WINDOW)
    agreement = blur(x * y, WINDOW) / np.sqrt(np.maximum(xx * yy, 4.0))
    return agreement, inside & (np.maximum(xx, yy) > ACTIVE)

def _changes(agreement: np.ndarray, active: np.ndarray) -> list[tuple[int, int, int, int]]:
    low = ((agreement < DIFFER) & active).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(low)
    return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, area in stats[1:n] if area >= MIN_CHANGE]


def within(doc: Document) -> list[dict[str, Any]]:
    """Pairs of photographs of one page that share a part, in the form of the duplicate check. Panels
    of one picture are left to that check: they are often the channels of one photograph."""
    items = pictures(doc)
    if len(items) < 2:
        return []
    grays = [_decode(p.jpeg) for p in items]
    matcher = Matcher(grays.__getitem__)
    out = []
    for i, j, mirrored, _votes in sorted(candidates(grays)):
        if items[i].location.get("source") == items[j].location.get("source"):
            continue
        found = matcher.compare(i, j, mirrored)
        if found is None or (found.whole and not found.changes):
            continue
        a, b = items[i].location, items[j].location
        changes = [] if found.turn == 0 else [TRANSFORMS[found.turn]]
        if not 0.8 <= found.scale <= 1.25:
            changes.append(f"rescaled ×{1 / found.scale:.2f}")
        if found.stretch > STRETCHED:
            changes.append(f"stretched ×{found.stretch:.2f} in one direction")
        if not found.whole:
            changes.append("partly overlapping")
        if found.changes:
            changes.append(differs_note(len(found.changes)))
        text = f"{Location.from_dict(a).describe()} and {Location.from_dict(b).describe()}: similarity {found.agreement:.2f}"
        pair = {"first": a, "second": b, "transform": TRANSFORMS[found.turn], "changes": changes,
                "similarity": round(found.agreement, 3), "detail": round(found.agreement, 3), "scale": round(1 / found.scale, 2),
                "matched_by": "keypoints", "_rank": round(found.agreement + bool(found.changes), 4),
                "text": text + (f", {', '.join(changes)}" if changes else "")}
        if found.changes:
            pair["first"] = {**a, "differs": [list(x) for x, _ in found.changes]}
            pair["second"] = {**b, "differs": [list(y) for _, y in found.changes]}
        out.append(pair)
    return out


def differs_note(places: int) -> str:
    return f"content differs in {places} place{'s' if places > 1 else ''}"


DIFFERS = ("In some places the two copies of one image show different content, marked in the comparison: something was "
           "added to one of them or removed from it. Cropping, turning, stretching and recolouring do not do this; a "
           "label, an arrow or a scale bar placed on the image does, and so do two different images in one printed layout.")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS shared_pictures (
    id INTEGER PRIMARY KEY,
    sha256 TEXT NOT NULL,
    work TEXT NOT NULL,
    location TEXT NOT NULL,
    position INTEGER NOT NULL,
    digest TEXT NOT NULL,
    jpeg BLOB NOT NULL,
    searched INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS shared_pictures_sha ON shared_pictures(sha256);
CREATE INDEX IF NOT EXISTS shared_pictures_digest ON shared_pictures(digest);
"""


class SharedParts:
    """The picture table of a review database. Not thread-safe: the store serialises calls. The
    matches go to the table of `panelindex`, which must exist."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        for stmt in _SCHEMA.strip().split(";"):
            if stmt.strip():
                db.execute(stmt)
        db.commit()

    def replace(self, sha256: str, work: str, items: list[Picture]) -> None:
        """Keep a document's pictures in place of those kept for it before. They are compared by
        the next `search`."""
        self.db.execute("DELETE FROM shared_pictures WHERE sha256 = ?", (sha256,))
        self.db.executemany(
            "INSERT INTO shared_pictures (sha256, work, location, position, digest, jpeg) VALUES (?,?,?,?,?,?)",
            [(sha256, work, json.dumps(p.location), p.position, hashlib.sha1(p.jpeg).hexdigest(), p.jpeg) for p in items])

    def search(self) -> set[str]:
        """Compare the pictures added since the last search with all others and store the pairs that
        share a part; returns the documents they concern."""
        holders: dict[str, list[tuple[int, str, str, str]]] = {}
        new: set[str] = set()
        for digest, position, sha, work, location, searched in self.db.execute(
                "SELECT digest, position, sha256, work, location, searched FROM shared_pictures ORDER BY position, id"):
            holders.setdefault(digest, []).append((position, sha, work, location))
            if not searched:
                new.add(digest)
        if cv2 is None or not new:
            return set()
        digests = sorted(holders)

        def load(n: int) -> np.ndarray:
            return _decode(self.db.execute("SELECT jpeg FROM shared_pictures WHERE digest = ? LIMIT 1", (digests[n],)).fetchone()[0])

        matcher = Matcher(load)
        changed: set[str] = set()
        for i, j, mirrored, _votes in sorted(candidates([load(n) for n in range(len(digests))],
                                                       {n for n, d in enumerate(digests) if d in new})):
            places = _places(holders[digests[i]], holders[digests[j]])
            if places is None:
                continue
            found = matcher.compare(i, j, mirrored)
            if found is not None and (found.changes or not found.whole):
                changed |= self._store(places[0], places[1], found)
        self.db.execute("UPDATE shared_pictures SET searched = 1 WHERE searched = 0")
        return changed

    def _store(self, a: tuple[str, str], b: tuple[str, str], found: Shared) -> set[str]:
        for (sha_a, loc_a), (sha_b, loc_b) in ((a, b), (b, a)):
            source_a, source_b = json.loads(loc_a).get("source"), json.loads(loc_b).get("source")
            for row, la, lb, method in self.db.execute(
                    "SELECT rowid, location_a, location_b, method FROM panel_matches WHERE sha_a = ? AND sha_b = ?",
                    (sha_a, sha_b)).fetchall():
                if json.loads(la).get("source") != source_a or json.loads(lb).get("source") != source_b:
                    continue
                if method != METHOD and not found.changes:
                    return set()  # known already
                self.db.execute("DELETE FROM panel_matches WHERE rowid = ?", (row,))
        own, theirs = json.loads(a[1]), json.loads(b[1])
        if found.changes:
            own["differs"], theirs["differs"] = [list(x) for x, _ in found.changes], [list(y) for _, y in found.changes]
        self.db.execute(
            "INSERT INTO panel_matches (sha_a, sha_b, location_a, location_b, transform, similarity, scale, method) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (a[0], b[0], json.dumps(own), json.dumps(theirs), INVERSE[found.turn], round(found.agreement, 3),
             round(found.scale, 3), METHOD))
        return {a[0], b[0]}


def _places(first: list[tuple[int, str, str, str]], second: list[tuple[int, str, str, str]]):
    """One place for each of two pictures that several documents may show: the documents where they
    stand highest. None when one document, or versions of one, hold both."""
    best = None
    for pa, sa, wa, la in first:
        for pb, sb, wb, lb in second:
            if sa != sb and wa != wb and (best is None or pa + pb < best[0]):
                best = (pa + pb, (sa, la), (sb, lb))
    return best[1:] if best else None
