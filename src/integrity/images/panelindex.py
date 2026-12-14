# SPDX-License-Identifier: AGPL-3.0-or-later
"""Image panels across papers: a fingerprint of every photographic panel of every checked paper,
kept in the review database, so that a panel reused in another paper of the collection is found.

Each panel is kept as a 63-bit perceptual hash in its eight orientations and a JPEG detail copy
of at most 128 pixels (about 3 kB). A new paper's panels are compared with every stored hash;
candidates whose thumbnails correlate are then verified on the detail copies: a near-exact copy,
or keypoints that agree on one transform over a shared area that correlates. Look-alike panels
(blot strips with similar bands, round dishes, dark blobs) pass the first steps but not the last.
Panels that recur in several papers are shared graphics and are not reported, nor are images on
the first page (publisher marks)."""
from __future__ import annotations

import importlib
import json
import sqlite3
import struct
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pymupdf

from ..model import Document, Finding, Location, Strength
from . import keypoints, panel_types, resize
from .ops import TRANSFORMS, box_blur3, correlation, phash, variants

_cv2: Any
try:
    _cv2 = importlib.import_module("cv2")
    _cv2.setNumThreads(1)
except ImportError:
    _cv2 = None

NAME = "cross_paper_images"
THUMB = 32
_THUMB_DIM = THUMB * THUMB
_THUMB_BLOB_BYTES = 4 + _THUMB_DIM
_THUMB_PREFILTER_MARGIN = 0.015  # safe margin for int8 quantization (<0.001 error) before exact float32 check
DETAIL = 128  # longer side of the detail copy
QUALITY = 90  # of the stored JPEG; both sides of a comparison go through it, so copies stay exact
HASH_DISTANCE = 14  # of 63 bits: loose, verification decides
CANDIDATE_CORRELATION = 0.58  # thumbnails, to pick candidates (all 246 real cross-paper matches >= 0.638)
MAX_CANDS_PER_PANEL = 48  # highest-correlating candidates verified per query panel (keeps O(1) SIFT at 100k+ panels)
EXACT_CORRELATION = 0.97  # detail copies this alike are the same image, no keypoints needed
MIN_INLIERS = 20  # keypoints agreeing on one transform (look-alike panels reach about 7) ...
SHARED_CORRELATION = 0.4  # ... over a shared area that correlates at least this well
COMMON = 3  # a panel matching this many other works is a shared graphic
MAX_PANELS_PER_PAPER = 200
MAX_PAIRS = 20  # listed in one finding
MAX_DETAIL_CACHE = 8000  # bounded LRU of decoded (detail, normalized 32x32 thumb) across papers
MAX_SIFT_CACHE = 24000  # bounded LRU of compact uint8 SIFT PanelFeatures (unmirrored, ~15 KB/panel)

INVERSE = (0, 3, 2, 1, 4, 5, 6, 7)  # the transform seen from the other panel

_SCHEMA = """
CREATE TABLE IF NOT EXISTS panels (
    id INTEGER PRIMARY KEY,
    sha256 TEXT NOT NULL,
    work TEXT NOT NULL,
    location TEXT NOT NULL,
    hash INTEGER NOT NULL,
    variants BLOB NOT NULL,
    detail BLOB NOT NULL,
    thumb BLOB
);
CREATE INDEX IF NOT EXISTS panels_sha ON panels(sha256);
CREATE INDEX IF NOT EXISTS panels_work ON panels(work);
CREATE TABLE IF NOT EXISTS panel_matches (
    sha_a TEXT NOT NULL,
    sha_b TEXT NOT NULL,
    location_a TEXT NOT NULL,
    location_b TEXT NOT NULL,
    transform INTEGER NOT NULL,
    similarity REAL NOT NULL,
    scale REAL NOT NULL,
    method TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS panel_matches_a ON panel_matches(sha_a);
CREATE INDEX IF NOT EXISTS panel_matches_b ON panel_matches(sha_b);
"""


@dataclass
class Panel:
    location: dict[str, Any]  # where it is in the paper (Location.to_dict)
    hash: int
    variants: np.ndarray  # 8 uint64 hashes, orientations as ops.variants
    jpeg: bytes  # the detail copy as stored
    detail: np.ndarray  # the stored copy decoded: at most DETAIL pixels on the longer side, uint8
    _thumb_cache: np.ndarray | None = None
    _thumb_variants_cache: list[np.ndarray] | None = None
    _thumb_norm_variants_cache: list[np.ndarray] | None = None

    @property
    def thumb(self) -> np.ndarray:
        if self._thumb_cache is None:
            self._thumb_cache = _thumb(self.detail)
        return self._thumb_cache

    @property
    def thumb_variants(self) -> list[np.ndarray]:
        if self._thumb_variants_cache is None:
            self._thumb_variants_cache = variants(self.thumb)
        return self._thumb_variants_cache

    @property
    def thumb_norm_variants(self) -> list[np.ndarray]:
        if self._thumb_norm_variants_cache is None:
            self._thumb_norm_variants_cache = [_thumb_norm(v) for v in self.thumb_variants]
        return self._thumb_norm_variants_cache


def _thumb(detail: np.ndarray) -> np.ndarray:
    return resize(detail.astype(np.float32), THUMB, THUMB)


def _thumb_norm(thumb: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-L2-norm flattened float32 thumbnail for fast dot-product correlation."""
    v = thumb.astype(np.float32).ravel()
    v = v - float(v.mean())
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-6 else np.zeros_like(v)


def _quantize_thumb(v: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize a unit-norm 1024-dim float32 thumbnail to int8 + float32 scale (<0.001 corr error)."""
    mx = float(np.abs(v).max())
    if mx <= 1e-9:
        return np.zeros(_THUMB_DIM, dtype=np.int8), 0.0
    scale = mx / 127.0
    q = np.clip(np.rint(v / scale), -127, 127).astype(np.int8)
    return q, scale


def _pack_thumb(q: np.ndarray, scale: float) -> bytes:
    return struct.pack("<f", scale) + q.tobytes()


def _unpack_thumb(blob: bytes) -> tuple[np.ndarray, float]:
    scale = float(struct.unpack_from("<f", blob, 0)[0])
    q = np.frombuffer(blob, dtype=np.int8, offset=4, count=_THUMB_DIM)
    return q, scale


def _encode(arr: np.ndarray) -> bytes:
    s = min(1.0, DETAIL / max(arr.shape))
    h, w = max(1, round(arr.shape[0] * s)), max(1, round(arr.shape[1] * s))
    small = np.ascontiguousarray(np.clip(resize(arr.astype(np.float32), h, w), 0, 255).astype(np.uint8))
    return pymupdf.Pixmap(pymupdf.csGRAY, w, h, small.tobytes(), False).tobytes("jpg", jpg_quality=QUALITY)


def _decode(data: bytes) -> np.ndarray:
    if _cv2 is not None:
        arr = _cv2.imdecode(np.frombuffer(data, dtype=np.uint8), _cv2.IMREAD_GRAYSCALE)
        if arr is not None:
            return arr
    pix = pymupdf.Pixmap(data)
    if pix.n != 1:
        pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()


def panels(doc: Document, *, cache: dict | None = None) -> list[Panel]:
    """Fingerprints of the photographic panels of a paper (the duplicate check's panels)."""
    from ..detectors import duplication as D
    from ..detectors.imagemeta import figure_location
    from . import locate

    # Skip page-1-only PDF images (publisher marks/logos), but keep LaTeX PDF figures (which have `source` set).
    figures = [
        f for f in doc.figures
        if f.gray is not None and len(f.pages) < 3 and not (f.source is None and f.pages == [1])
    ]
    locate([f for f in figures if not f.located])  # turns grey copies as drawn: before cutting panels
    raw_items: list[tuple[Any, tuple[int, int, int, int], np.ndarray]] = []
    for fig in figures:
        if fig.hidden_placements and not fig.placements:
            continue
        bg = D._background(fig.gray)
        for box in D._cached_panels(fig, cache):
            x0, y0, x1, y1 = box
            arr = fig.gray[y0:y1, x0:x1]
            if not D._photographic(arr, bg) or D._cached_drawn(fig, box, arr, cache) or D._single_band(arr, fig, box):
                continue
            raw_items.append((fig, box, arr))
            if len(raw_items) >= MAX_PANELS_PER_PAPER:
                break
        if len(raw_items) >= MAX_PANELS_PER_PAPER:
            break
    shared_cache: dict = {} if cache is None else cache
    panel_types.prefetch_drawn([arr for _, _, arr in raw_items], shared_cache)
    out: list[Panel] = []
    for fig, box, arr in raw_items:
        if panel_types.is_drawn(arr, shared_cache):
            continue
        small = resize(arr.astype(np.float32), 32, 32)
        vhashes = np.array([phash(v) for v in variants(small)], dtype=np.uint64)
        jpeg = _encode(arr)
        out.append(Panel(figure_location(fig, box).to_dict(), int(vhashes[0]), vhashes, jpeg, _decode(jpeg)))
    return out


@dataclass
class Match:
    panel: Panel  # of the paper being checked
    sha256: str  # of the other paper
    work: str  # work of the other paper (for COMMON deduplication)
    location: dict[str, Any]  # in the other paper
    transform: int  # orientation of the new panel that matches the stored one
    similarity: float
    method: str  # "exact copy" or "keypoints"
    scale: float = 1.0


def _exact_copy(new: np.ndarray, stored: np.ndarray, turn: int) -> tuple[str, float, float, int] | None:
    turned = variants(new.astype(np.float32))[turn]
    if abs(np.log((turned.shape[0] / turned.shape[1]) / (stored.shape[0] / stored.shape[1]))) <= 0.15:
        h, w = min(turned.shape[0], stored.shape[0]), min(turned.shape[1], stored.shape[1])
        corr = correlation(box_blur3(resize(turned, h, w)), box_blur3(resize(stored.astype(np.float32), h, w)))
        if corr >= EXACT_CORRELATION:
            return "exact copy", corr, 1.0, turn
    return None


def verify(
    new: np.ndarray,
    stored: np.ndarray,
    turn: int,
    *,
    fa: Any | None = None,
    fb: Any | None = None,
) -> tuple[str, float, float, int] | None:
    """Whether two detail copies show the same image: (method, similarity, scale, turn) or None."""
    exact = _exact_copy(new, stored, turn)
    if exact is not None:
        return exact
    if not keypoints.AVAILABLE:
        return None
    if fa is not None and len(fa.pts) < MIN_INLIERS:
        return None
    if fb is not None and len(fb.pts) < MIN_INLIERS:
        return None
    best = None
    a, b = new.astype(np.float32), stored.astype(np.float32)
    overlaps = (
        keypoints.match_features(fa, fb, min_inliers=MIN_INLIERS)
        if fa is not None and fb is not None
        else keypoints.find_overlaps([a, b])
    )
    for ov in overlaps:
        if ov.inliers < MIN_INLIERS:
            continue
        corr = keypoints.overlap_correlation(a, b, ov)
        if corr >= SHARED_CORRELATION and (best is None or corr > best[1]):
            best = ("keypoints", corr, ov.scale, INVERSE[ov.turn])
    return best


def find_candidate_hits(
    items: list[Panel],
    rows: list[tuple],
    *,
    stored_hashes: np.ndarray | None = None,
    stored_thumbs: np.ndarray | None = None,
    stored_scales: np.ndarray | None = None,
    exclude_work: str | None = None,
    n_stored: int | None = None,
) -> list[tuple[int, int, int]]:
    """Pure-CPU Hamming scan + optional in-memory quantized-thumbnail prefilter.

    Returns `(item_idx, row_idx, best_turn)` for stored rows within HASH_DISTANCE (and, when
    `stored_thumbs` is provided, within `CANDIDATE_CORRELATION - _THUMB_PREFILTER_MARGIN`),
    eliminating ~99.5% of random pHash collisions before touching SQLite or decoding JPEGs.
    """
    n_rows = len(rows) if n_stored is None else min(n_stored, len(rows))
    if not items or n_rows == 0:
        return []
    stored = (
        stored_hashes[:n_rows]
        if stored_hashes is not None and len(stored_hashes) >= n_rows
        else np.fromiter((np.uint64(np.int64(rows[i][4])) for i in range(n_rows)), dtype=np.uint64, count=n_rows)
    )
    use_thumbs = (
        stored_thumbs is not None
        and stored_scales is not None
        and len(stored_thumbs) >= n_rows
        and len(stored_scales) >= n_rows
    )
    thumb_floor = CANDIDATE_CORRELATION - _THUMB_PREFILTER_MARGIN
    hits: list[tuple[int, int, int]] = []
    for n, p in enumerate(items):
        dist = np.bitwise_count(stored[:, None] ^ p.variants[None, :])  # (n_rows, 8)
        cand = np.flatnonzero(dist.min(axis=1) <= HASH_DISTANCE)
        if cand.size == 0:
            continue
        if exclude_work is not None:
            keep_mask = np.fromiter((rows[int(r)][2] != exclude_work for r in cand), dtype=bool, count=cand.size)
            cand = cand[keep_mask]
            if cand.size == 0:
                continue
        turns = np.argmin(dist[cand], axis=1)
        if use_thumbs and stored_thumbs is not None and stored_scales is not None:
            tnv = p.thumb_norm_variants
            panel_hits: list[tuple[float, int, int]] = []
            for k in range(8):
                mask_k = turns == k
                if not np.any(mask_k):
                    continue
                rk = cand[mask_k]
                dots = (stored_thumbs[rk].astype(np.float32) @ tnv[k]) * stored_scales[rk]
                keep = dots >= thumb_floor
                for r_val, d_val in zip(rk[keep], dots[keep]):
                    panel_hits.append((float(d_val), int(r_val), k))
            if len(panel_hits) > MAX_CANDS_PER_PANEL:
                panel_hits.sort(reverse=True)
                panel_hits = panel_hits[:MAX_CANDS_PER_PANEL]
            for _, r_val, k in panel_hits:
                hits.append((n, r_val, k))
        else:
            for r_val, k_val in zip(cand, turns):
                hits.append((n, int(r_val), int(k_val)))
    return hits


def verify_hits(
    items: list[Panel],
    rows: list[tuple],
    hits: list[tuple[int, int, int]],
    details: dict[int, bytes],
    *,
    predecoded: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    newly_decoded: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    presift: dict[int, Any] | None = None,
    newly_sift: dict[int, Any] | None = None,
) -> tuple[list[Match], list[tuple[str, str]]]:
    """Pure-CPU verification of Hamming hits against fetched JPEG details (safe to run outside DB lock).

    Computes SIFT features at most once per query panel and reuses cached SIFT features for stored
    panels, eliminating redundant `detectAndCompute` calls across large panel collections.
    """
    decoded: dict[int, tuple[np.ndarray, np.ndarray]] = dict(predecoded) if predecoded else {}
    sift_stored: dict[int, Any] = dict(presift) if presift else {}
    sift_new: dict[int, Any] = {}
    found: dict[int, list[Match]] = {}
    for n, r, k in hits:
        row = rows[r]
        pid = row[0]
        pair = decoded.get(pid)
        if pair is None:
            raw_detail = details.get(pid)
            if raw_detail is None:
                continue
            other = _decode(raw_detail)
            pair = (other, _thumb_norm(_thumb(other)))
            decoded[pid] = pair
            if newly_decoded is not None:
                newly_decoded[pid] = pair
        other, other_thumb_norm = pair
        p = items[n]
        if float(np.dot(p.thumb_norm_variants[k], other_thumb_norm)) < CANDIDATE_CORRELATION:
            continue
        # Check exact copy before computing SIFT; also skip SIFT on `other` whenever the query
        # panel itself has fewer than MIN_INLIERS keypoints (e.g. small thin blot strips).
        verdict = _exact_copy(p.detail, other, k)
        if verdict is None and keypoints.AVAILABLE:
            fa = sift_new.get(n)
            if fa is None:
                fa = keypoints.extract_features(p.detail)
                sift_new[n] = fa
            if len(fa.pts) >= MIN_INLIERS:
                fb = sift_stored.get(pid)
                if fb is None:
                    fb = keypoints.extract_features(other, mirror=False)
                    sift_stored[pid] = fb
                    if newly_sift is not None:
                        newly_sift[pid] = fb
                if len(fb.pts) >= MIN_INLIERS:
                    verdict = verify(p.detail, other, k, fa=fa, fb=fb)
        if verdict is None:
            continue
        method, corr, scale, matched_turn = verdict
        found.setdefault(n, []).append(Match(p, row[1], row[2], json.loads(row[3]), matched_turn, corr, method, scale))
    out: list[Match] = []
    common: list[tuple[str, str]] = []
    for ms in found.values():
        if len({m.work for m in ms}) >= COMMON:  # a logo, a publisher mark, a template drawing
            common.extend((m.sha256, json.dumps(m.location)) for m in ms)
        else:
            out.extend(ms)
    return out, common


class PanelIndex:
    """The panel tables of a review database. Not thread-safe: the store serialises DB calls.

    Maintains an incremental in-memory hash table and a bounded LRU cache of decoded panel
    details + normalized thumbnails so repeated cross-paper searches avoid re-reading the full
    SQLite table and avoid re-decoding the same stored JPEGs on every paper.
    """

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self._all_rows: list[tuple[int, str, str, str, int]] | None = None
        self._all_hashes: np.ndarray | None = None
        self._all_thumbs: np.ndarray | None = None
        self._all_scales: np.ndarray | None = None
        self._n: int = 0
        self._detail_cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._sift_cache: OrderedDict[int, Any] = OrderedDict()
        for stmt in _SCHEMA.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                db.execute(stmt)
        existing_cols = {r[1] for r in db.execute("PRAGMA table_info(panels)").fetchall()}
        if "thumb" not in existing_cols:
            db.execute("ALTER TABLE panels ADD COLUMN thumb BLOB")
        db.commit()

    def _ensure_loaded(self) -> tuple[list[tuple[int, str, str, str, int]], np.ndarray, np.ndarray, np.ndarray, int]:
        if (
            self._all_rows is None
            or self._all_hashes is None
            or self._all_thumbs is None
            or self._all_scales is None
        ):
            raw_rows = self.db.execute("SELECT id, sha256, work, location, hash, thumb FROM panels").fetchall()
            n = len(raw_rows)
            cap = max(256, n)
            rows_list: list[tuple[int, str, str, str, int]] = []
            hashes = np.empty(cap, dtype=np.uint64)
            thumbs = np.zeros((cap, _THUMB_DIM), dtype=np.int8)
            scales = np.zeros(cap, dtype=np.float32)
            missing_idx: dict[int, int] = {}
            for i, r in enumerate(raw_rows):
                pid = int(r[0])
                h_int = int(r[4])
                rows_list.append((pid, str(r[1]), str(r[2]), str(r[3]), h_int))
                hashes[i] = np.uint64(np.int64(h_int))
                blob = r[5]
                if isinstance(blob, (bytes, bytearray)) and len(blob) == _THUMB_BLOB_BYTES:
                    q, sc = _unpack_thumb(bytes(blob))
                    thumbs[i] = q
                    scales[i] = sc
                else:
                    missing_idx[pid] = i
            # One-time backfill for legacy databases created before the `thumb` column existed
            if missing_idx:
                missing_ids = sorted(missing_idx)
                updates: list[tuple[bytes, int]] = []
                for off in range(0, len(missing_ids), 500):
                    chunk = missing_ids[off : off + 500]
                    ph = ",".join("?" * len(chunk))
                    for pid_val, jpeg_blob in self.db.execute(
                        f"SELECT id, detail FROM panels WHERE id IN ({ph})", chunk
                    ):
                        idx = missing_idx[int(pid_val)]
                        v = _thumb_norm(_thumb(_decode(jpeg_blob)))
                        q, sc = _quantize_thumb(v)
                        thumbs[idx] = q
                        scales[idx] = sc
                        updates.append((_pack_thumb(q, sc), int(pid_val)))
                if updates:
                    try:
                        self.db.executemany("UPDATE panels SET thumb = ? WHERE id = ?", updates)
                        self.db.commit()
                    except sqlite3.Error:
                        pass
            self._all_rows = rows_list
            self._all_hashes = hashes
            self._all_thumbs = thumbs
            self._all_scales = scales
            self._n = n
        return self._all_rows, self._all_hashes, self._all_thumbs, self._all_scales, self._n

    def snapshot_view(self) -> tuple[list[tuple[int, str, str, str, int]], np.ndarray, np.ndarray, np.ndarray, int]:
        """O(1) zero-copy read-only snapshot of stored panel metadata, hashes, and quantized thumbnails."""
        rows, hashes, thumbs, scales, n = self._ensure_loaded()
        return rows, hashes[:n], thumbs[:n], scales[:n], n

    def snapshot_arrays(self, work: str) -> tuple[list[tuple], np.ndarray]:
        """In-memory filtered metadata and contiguous uint64 hashes of all stored panels from other works."""
        all_rows, all_hashes, _thumbs, _scales, n = self._ensure_loaded()
        if n == 0:
            return [], np.empty(0, dtype=np.uint64)
        keep_idx = [i for i in range(n) if all_rows[i][2] != work]
        if len(keep_idx) == n:
            return list(all_rows[:n]), all_hashes[:n].copy()
        if not keep_idx:
            return [], np.empty(0, dtype=np.uint64)
        idx_arr = np.asarray(keep_idx, dtype=np.int64)
        return [all_rows[i] for i in keep_idx], np.ascontiguousarray(all_hashes[idx_arr])

    def snapshot(self, work: str) -> list[tuple]:
        """Lightweight metadata of all stored panels from other works: (id, sha256, work, location, hash)."""
        return self.snapshot_arrays(work)[0]

    def fetch_details(self, ids: set[int]) -> dict[int, bytes]:
        """Batch-fetch JPEG detail blobs for candidate panel IDs."""
        if not ids:
            return {}
        out: dict[int, bytes] = {}
        id_list = sorted(ids)
        for i in range(0, len(id_list), 500):
            chunk = id_list[i : i + 500]
            placeholders = ",".join("?" * len(chunk))
            for pid, blob in self.db.execute(f"SELECT id, detail FROM panels WHERE id IN ({placeholders})", chunk):
                out[pid] = blob
        return out

    def fetch_details_cached(self, ids: set[int]) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], dict[int, bytes]]:
        """Return `(predecoded_from_lru, raw_blobs_from_sqlite)` for `ids`, querying SQLite only on misses."""
        predecoded: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        missing: set[int] = set()
        for pid in ids:
            hit = self._detail_cache.get(pid)
            if hit is not None:
                self._detail_cache.move_to_end(pid)
                predecoded[pid] = hit
            else:
                missing.add(pid)
        raw_blobs = self.fetch_details(missing) if missing else {}
        return predecoded, raw_blobs

    def put_decoded(self, entries: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
        """Insert newly decoded `(detail, thumb_norm)` pairs into the bounded LRU cache."""
        for pid, pair in entries.items():
            self._detail_cache[pid] = pair
            self._detail_cache.move_to_end(pid)
        while len(self._detail_cache) > MAX_DETAIL_CACHE:
            self._detail_cache.popitem(last=False)

    def fetch_sift_cached(self, ids: set[int]) -> dict[int, Any]:
        """Return cached `PanelFeatures` for any stored panel IDs currently in the SIFT LRU."""
        out: dict[int, Any] = {}
        for pid in ids:
            hit = self._sift_cache.get(pid)
            if hit is not None:
                self._sift_cache.move_to_end(pid)
                out[pid] = hit
        return out

    def put_sift(self, entries: dict[int, Any]) -> None:
        """Insert newly computed `PanelFeatures` into the bounded SIFT LRU cache."""
        for pid, feat in entries.items():
            self._sift_cache[pid] = feat
            self._sift_cache.move_to_end(pid)
        while len(self._sift_cache) > MAX_SIFT_CACHE:
            self._sift_cache.popitem(last=False)

    def search(self, items: list[Panel], work: str) -> list[Match]:
        """Panels of other works with the same image content, also turned, cropped or rescaled."""
        return self._search(items, work)[0]

    def _search(self, items: list[Panel], work: str) -> tuple[list[Match], list[tuple[str, str]]]:
        """The matches, and the stored panels found to be shared graphics (SHA-256, location)."""
        if not items:
            return [], []
        rows, stored_hashes, stored_thumbs, stored_scales, n = self.snapshot_view()
        if n == 0:
            return [], []
        hits = find_candidate_hits(
            items, rows,
            stored_hashes=stored_hashes,
            stored_thumbs=stored_thumbs,
            stored_scales=stored_scales,
            exclude_work=work,
            n_stored=n,
        )
        if not hits:
            return [], []
        cand_ids = {rows[r][0] for _, r, _ in hits}
        predecoded, raw_blobs = self.fetch_details_cached(cand_ids)
        presift = self.fetch_sift_cached(cand_ids)
        newly: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        newly_sift: dict[int, Any] = {}
        matches, common = verify_hits(
            items, rows, hits, raw_blobs,
            predecoded=predecoded, newly_decoded=newly,
            presift=presift, newly_sift=newly_sift,
        )
        if newly:
            self.put_decoded(newly)
        if newly_sift:
            self.put_sift(newly_sift)
        return matches, common

    def linked(self, sha256: str) -> set[str]:
        """The papers that share an image with this one."""
        rows = self.db.execute("SELECT sha_b FROM panel_matches WHERE sha_a = ? UNION "
                               "SELECT sha_a FROM panel_matches WHERE sha_b = ?", (sha256, sha256))
        return {r[0] for r in rows}

    def commit_replace(self, sha256: str, work: str, items: list[Panel],
                       matches: list[Match], common: list[tuple[str, str]]) -> set[str]:
        """Write a paper's panels and precomputed matches; returns papers whose shared images changed."""
        before = self.linked(sha256)
        old_ids = [r[0] for r in self.db.execute("SELECT id FROM panels WHERE sha256 = ?", (sha256,)).fetchall()]
        self.db.execute("DELETE FROM panels WHERE sha256 = ?", (sha256,))
        self.db.execute("DELETE FROM panel_matches WHERE sha_a = ? OR sha_b = ?", (sha256, sha256))
        for sha, location in common:  # matched before, among fewer papers: no longer reported
            for a, b in self.db.execute(
                    "SELECT sha_a, sha_b FROM panel_matches WHERE (sha_a = ? AND location_a = ?) OR "
                    "(sha_b = ? AND location_b = ?)", (sha, location, sha, location)).fetchall():
                before |= {a, b}
            self.db.execute("DELETE FROM panel_matches WHERE (sha_a = ? AND location_a = ?) OR "
                            "(sha_b = ? AND location_b = ?)", (sha, location, sha, location))
        thumb_data = [_quantize_thumb(_thumb_norm(p.thumb)) for p in items]
        self.db.executemany(
            "INSERT INTO panels (sha256, work, location, hash, variants, detail, thumb) VALUES (?,?,?,?,?,?,?)",
            [
                (
                    sha256, work, json.dumps(p.location), int(np.int64(np.uint64(p.hash))),
                    b"", p.jpeg, _pack_thumb(q, sc),
                )
                for p, (q, sc) in zip(items, thumb_data)
            ],
        )
        self.db.executemany(
            "INSERT INTO panel_matches (sha_a, sha_b, location_a, location_b, transform, similarity, scale, method) "
            "VALUES (?,?,?,?,?,?,?,?)",
            [(sha256, m.sha256, json.dumps(m.panel.location), json.dumps(m.location), m.transform,
              round(m.similarity, 3), round(m.scale, 3), m.method) for m in matches])

        # Incrementally keep in-memory hash/thumbnail cache and LRU detail/SIFT caches in sync (O(K) on normal append!)
        for pid in old_ids:
            self._detail_cache.pop(pid, None)
            self._sift_cache.pop(pid, None)
        if (
            self._all_rows is not None
            and self._all_hashes is not None
            and self._all_thumbs is not None
            and self._all_scales is not None
        ):
            added = [
                (int(r[0]), str(r[1]), str(r[2]), str(r[3]), int(r[4]))
                for r in self.db.execute(
                    "SELECT id, sha256, work, location, hash FROM panels WHERE sha256 = ? ORDER BY id", (sha256,)
                ).fetchall()
            ]
            k_add = len(added)
            if not old_ids:
                # Fast append-only path (99.9% of harvest papers): geometric capacity growth, zero full-table copies
                if k_add:
                    new_n = self._n + k_add
                    if new_n > len(self._all_hashes):
                        new_cap = max(new_n, len(self._all_hashes) * 2)
                        nh = np.empty(new_cap, dtype=np.uint64)
                        nh[: self._n] = self._all_hashes[: self._n]
                        nt = np.zeros((new_cap, _THUMB_DIM), dtype=np.int8)
                        nt[: self._n] = self._all_thumbs[: self._n]
                        ns = np.zeros(new_cap, dtype=np.float32)
                        ns[: self._n] = self._all_scales[: self._n]
                        self._all_hashes, self._all_thumbs, self._all_scales = nh, nt, ns
                    self._all_rows.extend(added)
                    for offset_i, r in enumerate(added):
                        slot = self._n + offset_i
                        self._all_hashes[slot] = np.uint64(np.int64(r[4]))
                        if offset_i < len(thumb_data):
                            self._all_thumbs[slot] = thumb_data[offset_i][0]
                            self._all_scales[slot] = thumb_data[offset_i][1]
                    self._n = new_n
                    if k_add == len(items):
                        self.put_decoded({r[0]: (p.detail, _thumb_norm(p.thumb)) for r, p in zip(added, items)})
            else:
                # Replacement of an existing SHA: build fresh immutable arrays so concurrent snapshots stay safe
                keep = [i for i in range(self._n) if self._all_rows[i][1] != sha256]
                new_n = len(keep) + k_add
                new_cap = max(256, new_n)
                kept_rows = [self._all_rows[i] for i in keep] + added
                nh = np.empty(new_cap, dtype=np.uint64)
                nt = np.zeros((new_cap, _THUMB_DIM), dtype=np.int8)
                ns = np.zeros(new_cap, dtype=np.float32)
                if keep:
                    idx_arr = np.asarray(keep, dtype=np.int64)
                    nh[: len(keep)] = self._all_hashes[idx_arr]
                    nt[: len(keep)] = self._all_thumbs[idx_arr]
                    ns[: len(keep)] = self._all_scales[idx_arr]
                for offset_i, r in enumerate(added):
                    slot = len(keep) + offset_i
                    nh[slot] = np.uint64(np.int64(r[4]))
                    if offset_i < len(thumb_data):
                        nt[slot] = thumb_data[offset_i][0]
                        ns[slot] = thumb_data[offset_i][1]
                self._all_rows = kept_rows
                self._all_hashes, self._all_thumbs, self._all_scales = nh, nt, ns
                self._n = new_n
                if k_add == len(items):
                    self.put_decoded({r[0]: (p.detail, _thumb_norm(p.thumb)) for r, p in zip(added, items)})
        return before | {m.sha256 for m in matches}

    def replace(self, sha256: str, work: str, items: list[Panel]) -> set[str]:
        """Store a paper's panels and their matches with earlier papers, replacing what was stored
        for it before; returns the papers whose shared images changed."""
        matches, common = self._search(items, work)
        return self.commit_replace(sha256, work, items, matches, common)

    def matches_of(self, sha256: str) -> list[dict[str, Any]]:
        """Every stored match of this paper, seen from it: its panel first, the other paper's second."""
        out = []
        for a, b, la, lb, k, sim, scale, method in self.db.execute(
                "SELECT sha_a, sha_b, location_a, location_b, transform, similarity, scale, method FROM panel_matches "
                "WHERE sha_a = ? OR sha_b = ?", (sha256, sha256)):
            mine = a == sha256
            out.append({"other": b if mine else a, "own": json.loads(la if mine else lb),
                        "theirs": json.loads(lb if mine else la), "transform": k if mine else INVERSE[k],
                        "similarity": sim, "scale": scale if mine else 1 / scale, "method": method})
        out.sort(key=lambda m: (not m["own"].get("differs"), (m["own"].get("page") or 0), -m["similarity"]))
        return out


def finding(matches: list[dict[str, Any]], papers: dict[str, dict[str, Any]]) -> Finding | None:
    """One finding for all the images a paper shares with other papers of the collection.
    `papers` gives, for each other paper's SHA-256, its id, title and format when it is stored."""
    from .sharedparts import DIFFERS, differs_note

    if not matches:
        return None
    pairs = []
    for m in matches[:MAX_PAIRS]:
        other = papers.get(m["other"]) or {}
        own, theirs = Location.from_dict(m["own"]), Location.from_dict(m["theirs"])
        changes = [] if m["transform"] == 0 else [TRANSFORMS[m["transform"]]]
        if not 0.8 <= m["scale"] <= 1.25:
            changes.append(f"rescaled ×{1 / m['scale']:.2f}")
        if m["own"].get("differs"):
            changes.append(differs_note(len(m["own"]["differs"])))
        title = other.get("title") or "another paper"
        title = title if len(title) <= 60 else title[:57].rstrip() + "…"
        second = {**m["theirs"], "paper": other.get("id"), "format": other.get("format"), "title": other.get("title")}
        pairs.append({"first": m["own"], "second": second, "transform": TRANSFORMS[m["transform"]],
                      "changes": changes, "similarity": m["similarity"], "scale": round(1 / m["scale"], 2),
                      "matched_by": "whole panel" if m["method"] == "exact copy" else "keypoints",
                      "other": {"sha256": m["other"], "id": other.get("id"), "title": other.get("title")},
                      "text": f"{own.describe()} and {theirs.describe()} of “{title}”: similarity {m['similarity']:.2f}"
                              + (f", {', '.join(changes)}" if changes else "")})
    others = list(dict.fromkeys(m["other"] for m in matches))
    edited = any(m["own"].get("differs") for m in matches)
    where = "another paper" if len(others) == 1 else f"{len(others)} other papers"
    total = len(matches)
    evidence = []
    for sha in others[:3]:
        mine = [m for m in matches if m["other"] == sha]
        own_pages = sorted({m["own"].get("page") for m in mine if m["own"].get("page")})
        their_pages = sorted({m["theirs"].get("page") for m in mine if m["theirs"].get("page")})
        pages = (f": {len(mine)} panel{'s' if len(mine) > 1 else ''}"
                 + (f" on page {', '.join(map(str, own_pages))} here" if own_pages else "")
                 + (f", page {', '.join(map(str, their_pages))} there" if their_pages else ""))
        evidence.append(f"“{(papers.get(sha) or {}).get('title') or 'another paper'}”{pages}")
    return Finding(
        detector=NAME, category="image_reuse_across_papers", strength=Strength.MODERATE,
        title=(f"Image content also appears in {where} of this collection ({total} panel{'s' if total > 1 else ''})"
               + (", and one copy was changed" if edited else "")),
        evidence="; ".join(evidence) + ("; …" if len(others) > 3 else ""),
        location=Location.from_dict(matches[0]["own"]),
        explanation=("A panel of this paper shows the same image as a panel of another paper checked into this "
                     "collection, in whole or in part. This can be legitimate: the same authors showing an image "
                     "again with a citation, or a figure reused under licence. It matters when the image stands for "
                     "different samples, conditions or experiments in the two papers. Compare both panels, their "
                     "labels and figure legends, and whether the reuse is acknowledged."
                     + (" " + DIFFERS if edited else "")),
        details={"pairs": pairs, "total_pairs": total, "papers": sorted(others)},
    )
