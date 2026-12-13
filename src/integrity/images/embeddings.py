# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learned image features for finding candidate pairs of panels that may show the same image.

Each panel is described by DINOv2-small features (a vision model trained without labels) of the
whole panel in its eight orientations and of five tiles (the four quarters and the centre). Two
panels are similar when any of these agree; each panel's most similar panels are candidates,
and only candidates that a strict geometric check confirms are reported (`keypoints.verify_pair`).
Features find copies that are recropped, zoomed, rotated, recoloured or overlap in part, where
keypoints over all panels at once and hashes of whole panels miss them; on their own they also
rate look-alike micrographs as similar, hence the geometric check.

Optional: needs onnxruntime (the `learned` extra) and the model file, which is downloaded only
on request (`integrity models download`, about 85 MB, Apache-2.0) into the models folder
(INTEGRITY_MODELS, or the user data folder)."""
from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
from pathlib import Path

import numpy as np

MODEL_NAME = "dinov2-small"
MODEL_URL = "https://huggingface.co/onnx-community/dinov2-small/resolve/main/onnx/model.onnx"
MODEL_SHA256 = "f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a"
MODEL_BYTES = 88_532_934
MODEL_SOURCE = "facebook/dinov2-small (Apache-2.0), ONNX conversion by onnx-community on Hugging Face"

SIDE = 224  # model input size
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
BATCH = 32
THREADS = 4  # inference threads
TOP = 5  # candidates per panel
FLOOR = 0.8  # candidates less similar than this are not checked

_session = None
_session_path: Path | None = None
_session_lock = threading.Lock()
_gpu_client = None


def attach_gpu(client) -> None:
    """Connect a harvest worker to its coordinator's shared DINOv2 process."""
    global _gpu_client
    _gpu_client = client


def default_models_dir() -> Path:
    if os.environ.get("INTEGRITY_MODELS"):
        return Path(os.environ["INTEGRITY_MODELS"])
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "integrity" / "models"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "integrity" / "models"


def model_path(folder: str | Path | None = None) -> Path:
    return Path(folder or default_models_dir()) / MODEL_NAME / "model.onnx"


def available(folder: str | Path | None = None) -> bool:
    """Whether learned features can be used: onnxruntime and OpenCV installed, the model downloaded."""
    try:
        import cv2  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return model_path(folder).is_file()


def status(folder: str | Path | None = None) -> dict:
    path = model_path(folder)
    try:
        import onnxruntime  # noqa: F401
        runtime = True
    except ImportError:
        runtime = False
    return {"folder": str(path.parent), "model": path.is_file(), "runtime": runtime,
            "size": path.stat().st_size if path.is_file() else 0, "source": MODEL_SOURCE}


def download(folder: str | Path | None = None, progress=None) -> Path:
    """Download the model file, check its size and SHA-256, and move it into place."""
    if not MODEL_URL.startswith("https://"):
        raise OSError(f"refusing non-HTTPS model URL: {MODEL_URL}")
    path = model_path(folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.part")
    request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "integrity"})
    digest, done = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
            while chunk := response.read(1 << 20):
                done += len(chunk)
                if done > MODEL_BYTES:
                    raise OSError(f"the downloaded model exceeded its expected size ({MODEL_BYTES} bytes)")
                out.write(chunk)
                digest.update(chunk)
                if progress:
                    progress(done, MODEL_BYTES)
        if done != MODEL_BYTES or digest.hexdigest() != MODEL_SHA256:
            raise OSError(f"the downloaded model does not match its published checksum ({done} bytes)")
        part.replace(path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return path


_PREFERRED_PROVIDERS = (
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)


def _select_providers(ort_mod) -> list[str]:
    """Choose best available ONNX Runtime execution provider (GPU when available, else CPU).

    Honours `INTEGRITY_ONNX_PROVIDERS` (comma-separated) when set.
    """
    avail = set(ort_mod.get_available_providers() or ())
    override = os.environ.get("INTEGRITY_ONNX_PROVIDERS", "").strip()
    if override:
        requested = [p.strip() for p in override.split(",") if p.strip()]
        chosen = [p for p in requested if not avail or p in avail]
        return chosen or ["CPUExecutionProvider"]
    chosen = [p for p in _PREFERRED_PROVIDERS if p in avail]
    return chosen or ["CPUExecutionProvider"]


def _onnx_threads() -> int:
    raw = os.environ.get("INTEGRITY_ONNX_THREADS", "").strip()
    if raw.isdigit() and int(raw) >= 1:
        return int(raw)
    return THREADS


def _model(folder=None):
    global _session, _session_path
    path = model_path(folder)
    with _session_lock:
        if _session is None or _session_path != path:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = _onnx_threads()
            opts.inter_op_num_threads = 1
            providers = _select_providers(ort)
            try:
                _session = ort.InferenceSession(str(path), opts, providers=providers)
            except Exception:
                _session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            _session_path = path
        return _session


def _input(gray: np.ndarray, *, med: float | None = None) -> np.ndarray:
    """A grey panel letterboxed into SIDE x SIDE (padded with its median), as normalised RGB."""
    import cv2

    g = np.clip(gray, 0, 255).astype(np.float32)
    h, w = g.shape
    s = SIDE / max(h, w)
    if s != 1.0:
        r = cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    else:
        r = g
    fill = float(np.median(g)) if med is None else med
    out = np.full((SIDE, SIDE), fill, np.float32)
    y0, x0 = (SIDE - r.shape[0]) // 2, (SIDE - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return (np.repeat(out[None] / 255.0, 3, axis=0) - MEAN) / STD


def _embed_batch(x: np.ndarray) -> np.ndarray:
    session = _model()
    in_name = session.get_inputs()[0].name
    h = session.run(None, {in_name: x})[0]
    f = np.concatenate([h[:, 0], h[:, 1:].mean(axis=1)], axis=1)
    norms = np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    return f / norms


def _embed_inputs(inputs: list[np.ndarray]) -> np.ndarray:
    """Unit-length features from pre-formatted (3, SIDE, SIDE) tensors."""
    feats = []
    for n in range(0, len(inputs), BATCH):
        batch = inputs[n:n + BATCH]
        result = _gpu_client.embed(batch) if _gpu_client is not None else None
        if result is None:
            result = _embed_batch(np.stack(batch).astype(np.float32, copy=False))
        feats.append(result)
    return np.vstack(feats)


def _embed(images: list[np.ndarray]) -> np.ndarray:
    """Unit-length features: the class token and the mean patch token, side by side."""
    return _embed_inputs([_input(g) for g in images])


def _orientations(a: np.ndarray) -> list[np.ndarray]:
    r = [np.rot90(a, k) for k in range(4)]
    return r + [np.fliplr(x) for x in r]


def _tiles(a: np.ndarray) -> list[np.ndarray]:
    h, w = a.shape
    return [a[:h // 2, :w // 2], a[:h // 2, w // 2:], a[h // 2:, :w // 2], a[h // 2:, w // 2:],
            a[h // 4:3 * h // 4, w // 4:3 * w // 4]]


def _panel_key(panel: np.ndarray) -> tuple:
    return (panel.shape, hash(np.ascontiguousarray(panel).tobytes()))


def _whole0_inputs(panel: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Resize once to <= SIDE and compute median once; returns (resized, median, base_input)."""
    import cv2

    g = np.clip(panel, 0, 255).astype(np.float32)
    med = float(np.median(g))
    h, w = g.shape
    s = SIDE / max(h, w)
    small = (cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
             if s != 1.0 else g)
    return small, med, _input(small, med=med)


def whole0_features(panels: list[np.ndarray], cache: dict | None = None) -> list[np.ndarray]:
    """Single-orientation whole-panel feature per panel (batched), cached for reuse by `_features`."""
    keys = [_panel_key(p) for p in panels]
    missing_idx: list[int] = []
    missing_inputs: list[np.ndarray] = []
    out: list[np.ndarray | None] = [None] * len(panels)
    for i, (p, pk) in enumerate(zip(panels, keys)):
        if cache is not None:
            full = cache.get(("emb", *pk))
            if full is not None:
                out[i] = full[0][0]
                continue
            w0 = cache.get(("emb0", *pk))
            if w0 is not None:
                out[i] = w0
                continue
        missing_idx.append(i)
        missing_inputs.append(_input(p))
    if missing_inputs:
        feats = _embed_inputs(missing_inputs)
        for i, feat in zip(missing_idx, feats):
            out[i] = feat
            if cache is not None:
                cache[("emb0",) + keys[i]] = feat
    return out  # type: ignore[return-value]


def _features(panel: np.ndarray, cache: dict | None) -> tuple[np.ndarray, np.ndarray]:
    """(whole panel in 8 orientations, 5 tiles) features of one panel, cached by its content."""
    pk = _panel_key(panel)
    key = ("emb", *pk)
    if cache is not None and key in cache:
        return cache[key]
    small, med, base_in = _whole0_inputs(panel)
    w0 = cache.get(("emb0", *pk)) if cache is not None else None
    orient_small = _orientations(small)
    tiles = _tiles(panel)
    if w0 is not None:
        inputs = [_input(v, med=med) for v in orient_small[1:]] + [_input(t) for t in tiles]
        f = _embed_inputs(inputs)
        whole = np.vstack([w0[None, :], f[:7]])
        tile_f = f[7:]
    else:
        inputs = [base_in] + [_input(v, med=med) for v in orient_small[1:]] + [_input(t) for t in tiles]
        f = _embed_inputs(inputs)
        whole, tile_f = f[:8], f[8:]
    out = (whole, tile_f)
    if cache is not None:
        cache[key] = out
    return out


def _features_batch(panels: list[np.ndarray], cache: dict | None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Compute `(whole[8, d], tiles[5, d])` for every panel using ONE cross-panel batched ONNX pass."""
    results: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(panels)
    # Deduplicate panels with identical content inside the same call so each unique panel embeds once
    pending_keys: dict[tuple, list[int]] = {}
    batch_inputs: list[np.ndarray] = []
    # Each job: (panel_key, w0_or_None, start_idx_in_batch, n_orient_in_batch, n_tiles_in_batch)
    jobs: list[tuple[tuple, np.ndarray | None, int, int, int]] = []

    for idx, panel in enumerate(panels):
        pk = _panel_key(panel)
        key = ("emb", *pk)
        if cache is not None and key in cache:
            results[idx] = cache[key]
            continue
        if pk in pending_keys:
            pending_keys[pk].append(idx)
            continue
        pending_keys[pk] = [idx]
        small, med, base_in = _whole0_inputs(panel)
        w0 = cache.get(("emb0", *pk)) if cache is not None else None
        orient_small = _orientations(small)
        tiles = _tiles(panel)
        start = len(batch_inputs)
        if w0 is not None:
            batch_inputs.extend(_input(v, med=med) for v in orient_small[1:])
            batch_inputs.extend(_input(t) for t in tiles)
            jobs.append((pk, w0, start, 7, 5))
        else:
            batch_inputs.append(base_in)
            batch_inputs.extend(_input(v, med=med) for v in orient_small[1:])
            batch_inputs.extend(_input(t) for t in tiles)
            jobs.append((pk, None, start, 8, 5))

    if batch_inputs:
        all_feats = _embed_inputs(batch_inputs)
        for pk, w0, start, n_or, n_ti in jobs:
            or_f = all_feats[start : start + n_or]
            ti_f = all_feats[start + n_or : start + n_or + n_ti]
            whole = np.vstack([w0[None, :], or_f]) if w0 is not None else or_f
            pair = (whole, ti_f)
            if cache is not None:
                cache[("emb",) + pk] = pair
            for idx in pending_keys[pk]:
                results[idx] = pair

    return results  # type: ignore[return-value]


def similarity(panels: list[np.ndarray], cache: dict | None = None) -> np.ndarray:
    """n x n: the best agreement between two panels' features (whole panels over the eight
    orientations, and tiles against tiles and whole panels for crops and partial overlaps)."""
    feats = _features_batch(panels, cache)
    W = np.stack([w for w, _ in feats])  # n x 8 x d
    P = np.stack([np.concatenate([w[:1], t]) for w, t in feats])  # n x 6 x d
    n, _, d = W.shape
    # BLAS matrix multiplications instead of unoptimized einsum loops
    s_whole = (W[:, 0] @ W.reshape(n * 8, d).T).reshape(n, n, 8).max(axis=2)
    P_flat = P.reshape(n * 6, d)
    s_part = (P_flat @ P_flat.T).reshape(n, 6, n, 6).max(axis=(1, 3))
    s = np.maximum(np.maximum(s_whole, s_whole.T), s_part)
    np.fill_diagonal(s, -1.0)
    return s


def candidates(panels: list[np.ndarray], skip=frozenset(), cache: dict | None = None) -> list[tuple[int, int]]:
    """Pairs (i < j) where one panel is among the other's TOP most similar, at FLOOR or above."""
    if len(panels) < 2:
        return []
    s = similarity(panels, cache)
    top = np.argsort(-s, axis=1)[:, :TOP]
    pairs = {(min(i, int(j)), max(i, int(j))) for i in range(len(panels)) for j in top[i] if s[i, j] >= FLOOR}
    return sorted(p for p in pairs if p not in skip)
