from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np

from src.metrics.ess import kish_ess

from .schedules import BetaSchedule
from .snis import clip_weights, normalize_log_weights


def _logsumexp(values: np.ndarray) -> float:
    max_val = np.max(values)
    return float(max_val + np.log(np.sum(np.exp(values - max_val))))


def _ensure_schedule_array(schedule: Union[Sequence[float], BetaSchedule]) -> np.ndarray:
    if isinstance(schedule, BetaSchedule):
        return schedule.betas
    arr = np.asarray(schedule, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("beta schedule must be a 1D array of length >= 2")
    if not np.isclose(arr[0], 0.0):
        raise ValueError("schedule must start at beta=0")
    if not np.isclose(arr[-1], 1.0):
        raise ValueError("schedule must end at beta=1")
    if not np.all(np.diff(arr) > 0.0):
        raise ValueError("schedule must be strictly increasing")
    return arr


@dataclass(frozen=True)
class AISResult:
    betas: np.ndarray
    log_weights: np.ndarray
    normalized_log_weights: np.ndarray
    normalized_weights: np.ndarray
    clipped_weights: np.ndarray
    ess_history: np.ndarray
    cess_history: np.ndarray
    log_weights_history: Tuple[np.ndarray, ...]
    final_ess: float
    final_ess_clipped: float


def run_ais(
    energies: Sequence[float],
    log_q: Sequence[float],
    schedule: Union[Sequence[float], BetaSchedule],
    *,
    com_correction: Optional[Sequence[float]] = None,
    clip_fraction: float = 0.0,
) -> AISResult:
    energies_arr = np.asarray(energies, dtype=np.float64)
    log_q_arr = np.asarray(log_q, dtype=np.float64)
    if energies_arr.shape != log_q_arr.shape:
        raise ValueError("energies and log_q must have identical shapes")

    schedule_arr = _ensure_schedule_array(schedule)

    log_weights = -log_q_arr.copy()
    if com_correction is not None:
        correction = np.asarray(com_correction, dtype=np.float64)
        if correction.shape != log_weights.shape:
            raise ValueError("com_correction must match energies shape")
        log_weights -= correction

    log_weight_history: list[np.ndarray] = []
    stage_ess: list[float] = []
    stage_cess: list[float] = []

    for beta_prev, beta_next in zip(schedule_arr[:-1], schedule_arr[1:]):
        delta_beta = beta_next - beta_prev
        log_weights = log_weights - delta_beta * energies_arr
        log_weight_history.append(log_weights.copy())

        stable_weights = np.exp(log_weights - np.max(log_weights))
        stage_ess.append(kish_ess(stable_weights))
        stage_cess.append(stage_ess[-1])

    normalized_log = normalize_log_weights(log_weights)
    weights = np.exp(normalized_log)
    clipped = clip_weights(weights, clip_fraction)
    clipped_sum = np.sum(clipped)
    if clipped_sum <= 0.0:
        raise ValueError("clipped weights summed to zero; decrease clip_fraction")
    clipped_normalized = clipped / clipped_sum

    final_ess = kish_ess(weights)
    final_ess_clipped = kish_ess(clipped_normalized)

    return AISResult(
        betas=schedule_arr,
        log_weights=log_weights,
        normalized_log_weights=normalized_log,
        normalized_weights=weights,
        clipped_weights=clipped_normalized,
        ess_history=np.asarray(stage_ess, dtype=np.float64),
        cess_history=np.asarray(stage_cess, dtype=np.float64),
        log_weights_history=tuple(log_weight_history),
        final_ess=final_ess,
        final_ess_clipped=final_ess_clipped,
    )
