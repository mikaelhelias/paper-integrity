# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the shared DINOv2 boundary without installing CUDA in the test environment."""
import multiprocessing as mp

import numpy as np

from integrity.images import embeddings as emb
from integrity.images.gpu import _Client, _view


def test_gpu_sends_bounded_batches_in_input_order(monkeypatch):
    class Service:
        def __init__(self):
            self.sizes = []

        def send(self, count):
            self.sizes.append(count)

        def poll(self, timeout):
            return True

        def recv(self):
            return _view(client.buffer)[:self.sizes[-1], :, 0, 0].copy()

    service = Service()
    client = _Client(mp.get_context("spawn"), service)
    monkeypatch.setattr(emb, "_gpu_client", client)
    inputs = [np.broadcast_to(np.float32(i), (3, emb.SIDE, emb.SIDE)) for i in range(emb.BATCH + 1)]
    features = emb._embed_inputs(inputs)
    np.testing.assert_array_equal(features[:, 0], np.arange(len(inputs)))
    assert service.sizes == [emb.BATCH, 1]


def test_gpu_timeout_retries_same_inputs_locally_and_never_reads_late_reply(monkeypatch):
    class Stalled:
        def __init__(self):
            self.calls = 0

        def send(self, count):
            self.calls += 1

        def poll(self, timeout):
            return False

    service = Stalled()
    client = _Client(mp.get_context("spawn"), service)
    monkeypatch.setattr(emb, "_gpu_client", client)
    monkeypatch.setattr(emb, "_embed_batch", lambda x: x[:, :, 0, 0])
    for i in (1, 2):
        panel = np.full((3, emb.SIDE, emb.SIDE), i, dtype=np.float32)
        np.testing.assert_array_equal(emb._embed_inputs([panel]), [[i, i, i]])
    assert client.disabled.is_set()
    assert service.calls == 1
