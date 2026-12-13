# SPDX-License-Identifier: AGPL-3.0-or-later
"""Drawn or photographic: whether a panel is a chart, plot, table, schematic, cartoon or text,
rather than a photograph, micrograph or blot, from its learned features (`embeddings`).

A logistic regression on the DINOv2-small features of the whole panel (`rules/panel_types.json`),
trained on panels of biomedical papers labelled by type. The duplicate-image check leaves out
panels it calls drawn: identical axes, plot markers and legends are not image reuse. Used only
when the learned-feature model is installed; the check's own tests for drawn panels apply always."""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

import numpy as np

DRAWN = 0.6  # probability above which a panel is taken for a drawing


@lru_cache(maxsize=1)
def _model() -> tuple[np.ndarray, float]:
    data = json.loads(resources.files("integrity").joinpath("rules").joinpath("panel_types.json").read_text(encoding="utf-8"))
    return np.asarray(data["weights"], np.float64), float(data["bias"])


def drawn_probability(feature: np.ndarray) -> float:
    """Probability that a panel with this feature (unit length, as `embeddings` computes it) is drawn."""
    w, b = _model()
    return float(1 / (1 + np.exp(-(float(np.asarray(feature, np.float64) @ w) + b))))


def prefetch_drawn(panels: list[np.ndarray], cache: dict | None) -> None:
    """Batch-compute the single-orientation feature needed by `is_drawn` for all panels at once
    (1 forward pass per panel instead of 13)."""
    from . import embeddings

    if is_drawn is not _default_is_drawn:
        return  # caller/test overrode is_drawn
    if panels and cache is not None and embeddings.available() and embeddings.model_path().is_file():
        embeddings.whole0_features([np.asarray(p, np.float32) for p in panels], cache)


def is_drawn(panel: np.ndarray, cache: dict | None = None) -> bool:
    """Whether the learned features call a panel drawn; False when the model is not installed."""
    from . import embeddings

    if not embeddings.available():
        return False
    feat = embeddings.whole0_features([np.asarray(panel, np.float32)], cache)[0]
    return drawn_probability(feat) >= DRAWN


_default_is_drawn = is_drawn
