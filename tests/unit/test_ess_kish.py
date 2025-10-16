from __future__ import annotations

import numpy as np

from src.metrics.ess import kish_ess


def test_kish_ess_uniform_weights() -> None:
    weights = np.ones(10)
    ess = kish_ess(weights)
    assert np.isclose(ess, 1.0)


def test_kish_ess_degenerate_weights() -> None:
    weights = np.array([1.0, 0.0, 0.0, 0.0])
    ess = kish_ess(weights)
    assert np.isclose(ess, 0.25)


def test_kish_ess_is_scale_invariant() -> None:
    weights = np.array([0.1, 0.2, 0.7])
    scaled = weights * 5.0
    ess = kish_ess(weights)
    ess_scaled = kish_ess(scaled)
    assert np.isclose(ess, ess_scaled)
