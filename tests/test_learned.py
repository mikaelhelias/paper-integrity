# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learned-feature candidates in the duplicate-image check: pairwise verification, the stage in
the check (with a stand-in for the features), the model download and its status command."""
from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest

from conftest import by_category
from test_images import cells, pdf_with_images, png

cv2 = pytest.importorskip("cv2")

from integrity.images import embeddings, keypoints  # noqa: E402


def _zoomed_part(a: np.ndarray, box, size) -> np.ndarray:
    x0, y0, x1, y1 = box
    return cv2.resize(a[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_CUBIC)


def test_pair_verification_finds_a_zoomed_mirrored_part_and_not_another_image():
    a = cells(5, 480)
    part = _zoomed_part(a, (100, 120, 340, 360), 400)  # a zoomed view of part of the panel
    ov = keypoints.verify_pair(a.astype(np.float32), part.astype(np.float32))
    assert ov is not None and ov.inliers >= keypoints.PAIR_MIN_INLIERS and not ov.mirrored
    assert 0.5 < ov.scale < 0.7  # 240 px of panel a shown at 400 px
    assert keypoints.overlap_correlation(a.astype(np.float32), part.astype(np.float32), ov) > 0.8
    mirrored = keypoints.verify_pair(a.astype(np.float32), part[:, ::-1].astype(np.float32))
    assert mirrored is not None and mirrored.mirrored
    assert keypoints.verify_pair(a.astype(np.float32), cells(6, 400).astype(np.float32)) is None


def test_learned_candidates_are_reported_when_confirmed(tmp_path, check, monkeypatch):
    from integrity.detectors import duplication

    a, other = cells(7, 480), cells(8, 480)
    part = (0.8 * _zoomed_part(a, (60, 60, 300, 300), 400) + 30).astype(np.uint8)  # zoomed and recoloured
    images = [(png(a), (72, 100, 232, 260)), (png(other), (300, 100, 460, 260)), (png(part), (72, 400, 222, 550))]
    path = pdf_with_images(tmp_path / "learned.pdf", images)

    monkeypatch.setattr(keypoints, "find_overlaps", lambda *a, **k: [])  # leave the pair to the learned stage
    monkeypatch.setattr(embeddings, "available", lambda folder=None: False)
    assert by_category(check(path), "image_duplication") == []

    proposed = []

    def candidates(panels, skip=frozenset(), cache=None):
        pairs = [(i, j) for i in range(len(panels)) for j in range(i + 1, len(panels)) if (i, j) not in skip]
        proposed.extend(pairs)
        return pairs

    from integrity.images import panel_types

    monkeypatch.setattr(embeddings, "available", lambda folder=None: True)
    monkeypatch.setattr(embeddings, "candidates", candidates)
    monkeypatch.setattr(panel_types, "is_drawn", lambda panel, cache=None: False)
    found = by_category(check(path), "image_duplication")
    assert proposed and len(found) == 1
    pairs = found[0]["details"]["pairs"]
    assert len(pairs) == 1 and pairs[0]["matched_by"] == "learned features"  # the unrelated panel stays out
    assert {pairs[0]["first"]["bbox"][1] < 300, pairs[0]["second"]["bbox"][1] > 300} == {True}
    assert duplication._learned_matches  # the stage is part of the check


def test_shifted_views_in_one_figure_are_not_taken_for_a_comparison_grid(tmp_path, check):
    from test_images import composite

    field = cells(11, 600)
    views = [field[:300, x:x + 300] for x in (0, 150, 300)]  # three fields, each half over the next
    fig = composite(views)
    found = by_category(check(pdf_with_images(tmp_path / "fields.pdf", [(png(fig), (72, 100, 72 + fig.shape[1] * 0.5,
                                                                                    100 + fig.shape[0] * 0.5))])),
                        "image_duplication")
    assert found and found[0]["details"]["total_pairs"] >= 2
    assert all("partly overlapping" in p["changes"] for p in found[0]["details"]["pairs"])


def test_panel_type_classifier_weights_and_threshold(monkeypatch):
    from integrity.images import panel_types

    w, b = panel_types._model()
    assert w.shape == (768,) and np.isfinite(w).all() and np.isfinite(b)
    toward_drawn = w / np.linalg.norm(w)  # a unit feature along the weights is as drawn as can be
    assert panel_types.drawn_probability(toward_drawn) > panel_types.drawn_probability(-toward_drawn)
    monkeypatch.setattr(embeddings, "available", lambda folder=None: False)
    assert panel_types.is_drawn(np.zeros((40, 40), np.float32)) is False  # no model: nothing is left out


def test_panels_called_drawn_are_not_compared(tmp_path, check, monkeypatch):
    from integrity.images import panel_types

    a = cells(12, 320)
    images = [(png(a), (72, 100, 232, 260)), (png(np.fliplr(a)), (300, 100, 460, 260))]  # the image, and mirrored
    path = pdf_with_images(tmp_path / "twice.pdf", images)
    assert by_category(check(path), "image_duplication")
    monkeypatch.setattr(panel_types, "is_drawn", lambda panel, cache=None: True)
    assert by_category(check(path), "image_duplication") == []


@pytest.mark.skipif(not embeddings.available(), reason="learned-feature model not installed")
def test_classifier_tells_a_micrograph_from_a_bar_chart():
    from integrity.images import panel_types
    from test_images import _bar_chart

    photo, chart = embeddings._features(cells(13, 256).astype(np.float32), None)[0][0], \
        embeddings._features(_bar_chart().astype(np.float32), None)[0][0]
    assert panel_types.drawn_probability(photo) < 0.5 < panel_types.drawn_probability(chart)


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_model_download_is_checked_against_its_checksum(tmp_path, monkeypatch):
    data = b"model bytes"
    monkeypatch.setattr(embeddings.urllib.request, "urlopen", lambda request, timeout: _Response(data))
    with pytest.raises(OSError, match="checksum"):
        embeddings.download(tmp_path)
    assert not embeddings.model_path(tmp_path).exists() and not list(tmp_path.rglob("*.part"))
    monkeypatch.setattr(embeddings, "MODEL_SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(embeddings, "MODEL_BYTES", len(data))
    path = embeddings.download(tmp_path)
    assert path.read_bytes() == data and embeddings.status(tmp_path)["model"]


def test_models_status_command(tmp_path, capsys):
    from integrity.cli import main

    assert main(["models", "status", "--models", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "not downloaded" in out and str(tmp_path) in out and "in use:        no" in out
    assert not embeddings.available(tmp_path)


@pytest.mark.skipif(not embeddings.available(), reason="learned-feature model not installed")
def test_features_rate_a_turned_crop_above_an_unrelated_panel():
    from test_images import texture

    # an image of another kind: two micrographs of the same synthetic kind look alike to the
    # features, which is why every candidate is also matched geometrically
    a, other = cells(9, 256), texture(10, 256)
    turned = np.rot90(_zoomed_part(a, (32, 32, 224, 224), 256))
    s = embeddings.similarity([a.astype(np.float32), turned.astype(np.float32), other.astype(np.float32)])
    assert s[0, 1] > s[0, 2] and s[0, 1] >= embeddings.FLOOR
