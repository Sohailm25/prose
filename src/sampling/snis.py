from __future__ import annotations

from typing import Optional

import numpy as np


def compute_log_weights(
    energies: np.ndarray,
    log_q: np.ndarray,
    beta: float,
    com_correction: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute log-importance weights for SNIS."""
    energies_arr = np.asarray(energies, dtype=np.float64)
    log_q_arr = np.asarray(log_q, dtype=np.float64)
    if energies_arr.shape != log_q_arr.shape:
        raise ValueError("energies and log_q must share the same shape")
    log_w = -beta * energies_arr - log_q_arr
    if com_correction is not None:
        correction = np.asarray(com_correction, dtype=np.float64)
        if correction.shape != log_w.shape:
            raise ValueError("com_correction must match shape of energies")
        log_w = log_w - correction
    return log_w


def normalize_log_weights(log_weights: np.ndarray) -> np.ndarray:
    """Return log weights normalized so exp(log_w) sums to 1."""
    log_weights_arr = np.asarray(log_weights, dtype=np.float64)
    max_log_w = np.max(log_weights_arr)
    stable = log_weights_arr - max_log_w
    log_norm = max_log_w + np.log(np.sum(np.exp(stable)))
    return log_weights_arr - log_norm


def weights_from_log(log_weights: np.ndarray) -> np.ndarray:
    """Return normalized importance weights from log weights."""
    normalized_log = normalize_log_weights(log_weights)
    weights = np.exp(normalized_log)
    return weights


def incremental_log_weights(energies: np.ndarray, beta_prev: float, beta_next: float) -> np.ndarray:
    """Compute incremental log weight contribution for AIS between betas."""
    if beta_next < beta_prev:
        raise ValueError("beta_next must be >= beta_prev")
    delta_beta = beta_next - beta_prev
    return -delta_beta * np.asarray(energies, dtype=np.float64)


def accumulate_log_weights(current: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Add incremental log weights to the running total."""
    current_arr = np.asarray(current, dtype=np.float64)
    delta_arr = np.asarray(delta, dtype=np.float64)
    if current_arr.shape != delta_arr.shape:
        raise ValueError("current and delta must share shape")
    return current_arr + delta_arr


def clip_weights(weights: np.ndarray, clip_fraction: float = 0.002) -> np.ndarray:
    """Clip the largest weights to reduce variance."""
    if not (0.0 <= clip_fraction < 1.0):
        raise ValueError("clip_fraction must lie in [0, 1)")
    weights_arr = np.asarray(weights, dtype=np.float64)
    if clip_fraction == 0.0 or weights_arr.size == 0:
        return weights_arr
    threshold = np.quantile(weights_arr, 1.0 - clip_fraction)
    return np.minimum(weights_arr, threshold)
