# SPDX-License-Identifier: AGPL-3.0-or-later
"""One CUDA session shared by the harvest workers, with bounded shared input memory."""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from . import embeddings as emb

_SHAPE = (emb.BATCH, 3, emb.SIDE, emb.SIDE)
_PROVIDER = "CUDAExecutionProvider"


def _view(buffer):
    return np.frombuffer(buffer, dtype=np.float32).reshape(_SHAPE)


class _Client:
    def __init__(self, ctx, pipe):
        self.pipe = pipe
        self.buffer = ctx.RawArray("f", int(np.prod(_SHAPE)))
        self.lock = ctx.Lock()
        self.disabled = ctx.Event()

    def embed(self, inputs):
        # Only one outstanding request. Never reuse the channel after losing a reply.
        if self.disabled.is_set():
            return None
        if not self.lock.acquire(timeout=120):
            self.disabled.set()
            print("GPU lock timeout, using local DINOv2", file=sys.stderr, flush=True)
            return None
        try:
            if self.disabled.is_set():
                return None
            _view(self.buffer)[:len(inputs)] = inputs
            self.pipe.send(len(inputs))
            if not self.pipe.poll(90):
                raise TimeoutError("GPU did not respond")
            result = self.pipe.recv()
            if not isinstance(result, np.ndarray) or len(result) != len(inputs):
                raise RuntimeError(str(result))
            return result
        except (OSError, EOFError, RuntimeError) as exc:
            self.disabled.set()
            print(f"GPU unavailable ({exc}), using local DINOv2", file=sys.stderr, flush=True)
            return None
        finally:
            self.lock.release()


def _serve(pipe, buffer, runtime):
    # DLL and import search changes apply only to this spawned process.
    with pipe, ExitStack() as stack:
        if runtime is not None:
            sys.path.insert(0, str(runtime))
            if os.name == "nt":
                dirs = sorted({p.parent for p in runtime.rglob("*.dll")})
                os.environ["PATH"] = os.pathsep.join([*map(str, dirs), os.environ["PATH"]])
                for folder in dirs:
                    stack.enter_context(os.add_dll_directory(str(folder)))
        os.environ["INTEGRITY_ONNX_PROVIDERS"] = _PROVIDER
        import onnxruntime as ort

        if _PROVIDER not in ort.get_available_providers():
            raise RuntimeError(f"CUDA unavailable in {ort.__file__}")
        if runtime is not None and os.name == "nt":
            ort.preload_dlls(directory="")
        if hashlib.sha256(emb.model_path().read_bytes()).hexdigest() != emb.MODEL_SHA256:
            raise RuntimeError("Unexpected DINOv2 model checksum")
        session = emb._model()
        if session.get_providers()[0] != _PROVIDER:
            raise RuntimeError("DINOv2 did not start on CUDA")
        session.disable_fallback()
        x = _view(buffer)
        if not np.isfinite(emb._embed_batch(x[:1])).all():
            raise RuntimeError("Non-finite output during GPU warmup")
        pipe.send(f"DINOv2 ready on {_PROVIDER}, PID {os.getpid()}, ONNX Runtime {ort.__version__}")
        total = 0
        while True:
            try:
                count = pipe.recv()
            except EOFError:
                break
            if count is None:
                break
            try:
                features = emb._embed_batch(x[:count])
                if not np.isfinite(features).all():
                    raise RuntimeError("Non-finite GPU features")
            except Exception as exc:
                pipe.send(str(exc))
                break
            pipe.send(features)
            if not total or (total + count) // 1000 > total // 1000:
                print(f"CUDA DINOv2 processed {total + count} inputs", flush=True)
            total += count


@contextmanager
def shared_gpu(runtime: Path | None = None):
    """Start before opening the worker pool. Refuse to start a GPU run on a CPU-only runtime."""
    if emb._gpu_client is not None:
        raise RuntimeError("A GPU worker is already attached")
    ctx = mp.get_context("spawn")
    local, remote = ctx.Pipe()
    client = _Client(ctx, local)
    process = ctx.Process(target=_serve, args=(remote, client.buffer, runtime), name="dinov2-cuda", daemon=True)
    process.start()
    remote.close()
    try:
        if not local.poll(120):
            raise TimeoutError("DINOv2 GPU startup timed out")
        try:
            print(local.recv(), flush=True)
        except EOFError as exc:
            raise RuntimeError("GPU startup failed, see worker error") from exc
        emb.attach_gpu(client)
        yield client
    finally:
        emb.attach_gpu(None)
        if process.is_alive() and not client.disabled.is_set():
            try:
                local.send(None)
            except OSError:
                pass
        local.close()
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join()
