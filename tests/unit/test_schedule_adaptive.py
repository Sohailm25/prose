from __future__ import annotations

import numpy as np

from src.sampling import snis
from src.sampling.schedules import adaptive_beta_step, build_adaptive_schedule, geometric_beta_schedule
from src.metrics.ess import kish_ess


def test_geometric_schedule_monotonic() -> None:
    schedule = geometric_beta_schedule(stages=5, gamma=1.5)
    assert np.isclose(schedule[0], 0.0)
    assert np.isclose(schedule[-1], 1.0)
    assert np.all(np.diff(schedule) > 0.0)


def test_adaptive_beta_step_hits_target_cess() -> None:
    delta_energy = np.array([2.0, 4.0, 6.0, 8.0])
    current_beta = 0.2
    target_beta = 1.0
    target_cess = 0.6
    current_log_weights = np.zeros_like(delta_energy)

    def delta_log_weight_fn(beta: float) -> np.ndarray:
        return -(beta - current_beta) * delta_energy

    next_beta, log_weights, cess = adaptive_beta_step(
        current_beta=current_beta,
        target_beta=target_beta,
        current_log_weights=current_log_weights,
        delta_log_weight_fn=delta_log_weight_fn,
        target_cess=target_cess,
        tol=1e-4,
        max_iter=50,
    )

    assert current_beta < next_beta <= target_beta
    weights = np.exp(log_weights - np.max(log_weights))
    ess = kish_ess(weights)
    assert np.isclose(ess, target_cess, atol=0.05)
    assert np.isclose(cess, ess, atol=1e-6)


def test_build_adaptive_schedule_limits_stage_count() -> None:
    energies = np.array([1.0, 2.0, 3.0])
    target_cess = 0.7

    def delta_fn(beta_prev: float, beta_next: float) -> np.ndarray:
        return -(beta_next - beta_prev) * energies

    schedule = build_adaptive_schedule(
        delta_log_weight_fn=delta_fn,
        target_cess=target_cess,
        max_stages=6,
    )

    assert np.isclose(schedule.betas[0], 0.0)
    assert np.isclose(schedule.betas[-1], 1.0)
    assert np.all(np.diff(schedule.betas) > 0.0)
    assert schedule.num_stages <= 6



def test_compute_log_weights_basic() -> None:
    energies = np.array([0.0, 1.0, 2.0])
    log_q = np.zeros_like(energies)
    log_w = snis.compute_log_weights(energies=energies, log_q=log_q, beta=1.0)
    normalized = snis.normalize_log_weights(log_w)
    weights = np.exp(normalized)

    expected_log_w = -energies
    assert np.allclose(log_w, expected_log_w)
    assert np.isclose(weights.sum(), 1.0)


def test_compute_log_weights_with_com_correction() -> None:
    energies = np.array([1.0, 1.0])
    log_q = np.zeros_like(energies)
    com = np.array([0.5, 0.0])
    log_w = snis.compute_log_weights(energies=energies, log_q=log_q, beta=1.0, com_correction=com)
    assert np.isclose(log_w[0], -1.5)
    assert np.isclose(log_w[1], -1.0)


def test_incremental_log_weights_match_full_temperature() -> None:
    energies = np.array([1.0, 2.0, 3.0])
    schedule = np.array([0.0, 0.5, 1.0])

    log_w = np.zeros_like(energies)
    for beta_prev, beta_next in zip(schedule[:-1], schedule[1:]):
        delta = snis.incremental_log_weights(energies, beta_prev=beta_prev, beta_next=beta_next)
        log_w = snis.accumulate_log_weights(log_w, delta)

    direct = snis.compute_log_weights(energies, log_q=np.zeros_like(energies), beta=1.0)
    normalized_iter = snis.normalize_log_weights(log_w)
    normalized_direct = snis.normalize_log_weights(direct)

    assert np.allclose(normalized_iter, normalized_direct)


def test_weight_clipping_limits_outliers() -> None:
    weights = np.array([1.0, 1.0, 100.0, 0.5])
    clipped = snis.clip_weights(weights, clip_fraction=0.25)
    threshold = np.quantile(weights, 1 - 0.25)
    assert np.all(clipped <= threshold + 1e-9)
    assert clipped.shape == weights.shape


def test_convert_log_weights_to_weights_and_ess() -> None:
    log_w = np.array([0.0, -2.0, -4.0])
    weights = snis.weights_from_log(log_w)
    assert np.isclose(weights.sum(), 1.0)
    ess = kish_ess(weights)
    assert 0.0 < ess < 1.0
