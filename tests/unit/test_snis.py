from __future__ import annotations

import numpy as np

from src.metrics.ess import kish_ess
from src.sampling import (
    accumulate_log_weights,
    clip_weights,
    compute_log_weights,
    incremental_log_weights,
    normalize_log_weights,
    weights_from_log,
)


def test_compute_log_weights_basic() -> None:
    energies = np.array([0.0, 1.0, 2.0])
    log_q = np.zeros_like(energies)
    log_w = compute_log_weights(energies=energies, log_q=log_q, beta=1.0)
    normalized = normalize_log_weights(log_w)
    weights = np.exp(normalized)

    expected_log_w = -energies
    assert np.allclose(log_w, expected_log_w)
    assert np.isclose(weights.sum(), 1.0)


def test_compute_log_weights_with_com_correction() -> None:
    energies = np.array([1.0, 1.0])
    log_q = np.zeros_like(energies)
    com = np.array([0.5, 0.0])
    log_w = compute_log_weights(energies=energies, log_q=log_q, beta=1.0, com_correction=com)
    assert np.isclose(log_w[0], -1.5)
    assert np.isclose(log_w[1], -1.0)


def test_incremental_log_weights_match_full_temperature() -> None:
    energies = np.array([1.0, 2.0, 3.0])
    schedule = np.array([0.0, 0.5, 1.0])

    log_w = np.zeros_like(energies)
    for beta_prev, beta_next in zip(schedule[:-1], schedule[1:]):
        delta = incremental_log_weights(energies, beta_prev=beta_prev, beta_next=beta_next)
        log_w = accumulate_log_weights(log_w, delta)

    direct = compute_log_weights(energies, log_q=np.zeros_like(energies), beta=1.0)
    normalized_iter = normalize_log_weights(log_w)
    normalized_direct = normalize_log_weights(direct)

    assert np.allclose(normalized_iter, normalized_direct)


def test_weight_clipping_limits_outliers() -> None:
    weights = np.array([1.0, 1.0, 100.0, 0.5])
    clipped = clip_weights(weights, clip_fraction=0.25)
    threshold = np.quantile(weights, 1 - 0.25)
    assert np.all(clipped <= threshold + 1e-9)
    assert clipped.shape == weights.shape


def test_convert_log_weights_to_weights_and_ess() -> None:
    log_w = np.array([0.0, -2.0, -4.0])
    weights = weights_from_log(log_w)
    assert np.isclose(weights.sum(), 1.0)
    ess = kish_ess(weights)
    assert 0.0 < ess < 1.0
