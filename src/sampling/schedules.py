from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np

from src.metrics.ess import kish_ess


ArrayLike = np.ndarray


def geometric_beta_schedule(stages: int, gamma: float = 1.0) -> ArrayLike:
    """Return a monotonically increasing geometric annealing schedule in [0, 1].

    Parameters
    ----------
    stages:
        Number of discrete annealing stages. Must be >= 2 so that both endpoints exist.
    gamma:
        Shape exponent; gamma > 1 biases towards slower early growth, gamma < 1 towards
        faster growth.
    """
    if stages < 2:
        raise ValueError("stages must be >= 2")
    if gamma <= 0.0:
        raise ValueError("gamma must be positive")
    indices = np.arange(stages, dtype=np.float64)
    schedule = (indices / (stages - 1.0)) ** gamma
    schedule[0] = 0.0
    schedule[-1] = 1.0
    if not np.all(np.diff(schedule) > 0.0):
        raise AssertionError("geometric schedule must be strictly increasing")
    return schedule


def _compute_cess_from_log_weights(log_weights: ArrayLike) -> float:
    """Return conditional ESS/N for a set of log weights."""
    stable = np.asarray(log_weights, dtype=np.float64)
    max_log_w = np.max(stable)
    weights = np.exp(stable - max_log_w)
    return kish_ess(weights)


def _validate_beta_interval(current_beta: float, target_beta: float) -> None:
    if not (0.0 <= current_beta <= target_beta <= 1.0):
        raise ValueError("betas must lie in [0, 1] with current <= target")


def adaptive_beta_step(
    current_beta: float,
    target_beta: float,
    current_log_weights: ArrayLike,
    delta_log_weight_fn: Callable[[float], ArrayLike],
    target_cess: float,
    tol: float = 1e-3,
    max_iter: int = 64,
) -> Tuple[float, ArrayLike, float]:
    """Find the next beta in [current_beta, target_beta] that matches the target CESS.

    Parameters
    ----------
    current_beta:
        Current inverse-temperature value.
    target_beta:
        Maximum allowed beta (typically the end of the schedule).
    current_log_weights:
        Log weights accumulated up to ``current_beta``.
    delta_log_weight_fn:
        Callable returning the incremental log weights for a candidate beta in
        :math:`[current_beta, target_beta]`.
    target_cess:
        Desired conditional effective sample size ratio (0, 1].
    tol:
        Absolute tolerance for the CESS target used to terminate the bisection search.
    max_iter:
        Maximum number of bisection iterations.
    """
    _validate_beta_interval(current_beta, target_beta)
    if not (0.0 < target_cess <= 1.0):
        raise ValueError("target_cess must lie in (0, 1]")

    base_log = np.asarray(current_log_weights, dtype=np.float64)
    lower, upper = current_beta, target_beta
    best_beta = upper
    best_log_weights = base_log + delta_log_weight_fn(best_beta)
    best_cess = _compute_cess_from_log_weights(best_log_weights)

    if best_cess >= target_cess:
        return best_beta, best_log_weights, best_cess

    lower, upper = current_beta, target_beta
    for _ in range(max_iter):
        mid = 0.5 * (lower + upper)
        log_weights = base_log + delta_log_weight_fn(mid)
        cess = _compute_cess_from_log_weights(log_weights)
        if abs(cess - target_cess) <= tol:
            return mid, log_weights, cess
        if cess > target_cess:
            lower = mid
        else:
            upper = mid
            best_beta = mid
            best_log_weights = log_weights
            best_cess = cess
        if upper - lower < 1e-6:
            break
    return best_beta, best_log_weights, best_cess


@dataclass(frozen=True)
class BetaSchedule:
    """Container for AIS beta schedules and associated diagnostics."""

    betas: ArrayLike
    cess: ArrayLike
    log_weights: Tuple[ArrayLike, ...]

    def __post_init__(self) -> None:
        betas = np.asarray(self.betas, dtype=np.float64)
        cess = np.asarray(self.cess, dtype=np.float64)
        log_weights = tuple(np.asarray(lw, dtype=np.float64) for lw in self.log_weights)

        if betas.ndim != 1 or betas.size < 2:
            raise ValueError("betas must be a 1D array with at least two elements")
        if not np.isclose(betas[0], 0.0):
            raise ValueError("beta schedules must start at 0")
        if not np.isclose(betas[-1], 1.0):
            raise ValueError("beta schedules must terminate at 1")
        if not np.all(np.diff(betas) > 0.0):
            raise ValueError("betas must be strictly increasing")
        if cess.shape[0] != betas.size - 1:
            raise ValueError("cess must have length len(betas) - 1")
        if len(log_weights) != betas.size - 1:
            raise ValueError("log_weights must have len(betas) - 1 entries")

        object.__setattr__(self, "betas", betas)
        object.__setattr__(self, "cess", cess)
        object.__setattr__(self, "log_weights", log_weights)

    @property
    def num_stages(self) -> int:
        return int(self.betas.size)

    @property
    def deltas(self) -> ArrayLike:
        return np.diff(self.betas)


def build_adaptive_schedule(
    delta_log_weight_fn: Callable[[float, float], ArrayLike],
    target_cess: float,
    max_stages: int,
    *,
    beta_start: float = 0.0,
    beta_end: float = 1.0,
    tol: float = 1e-3,
) -> BetaSchedule:
    """Construct a monotone schedule using the conditional ESS heuristic.

    Parameters
    ----------
    delta_log_weight_fn:
        Callable accepting the previous and next beta values and returning the log-weight
        increment for that interval.
    target_cess:
        Desired conditional ESS/N per stage.
    max_stages:
        Maximum number of beta values (including both endpoints). Prevents degenerate
        schedules when the CESS cannot be satisfied.
    beta_start / beta_end:
        Start and end of the schedule; defaults to [0, 1].
    tol:
        Tolerance forwarded to :func:`adaptive_beta_step`.
    """
    if max_stages < 2:
        raise ValueError("max_stages must be >= 2")
    _validate_beta_interval(beta_start, beta_end)

    current_beta = beta_start
    initial_delta = delta_log_weight_fn(beta_start, beta_start)
    log_weights = np.zeros_like(np.asarray(initial_delta, dtype=np.float64))

    betas = [beta_start]
    cess_values = []
    log_weight_history: list[np.ndarray] = []

    while current_beta < beta_end and len(betas) < max_stages:
        def _delta(next_beta: float) -> np.ndarray:
            return delta_log_weight_fn(current_beta, next_beta)

        next_beta, candidate_log_weights, cess = adaptive_beta_step(
            current_beta=current_beta,
            target_beta=beta_end,
            current_log_weights=log_weights,
            delta_log_weight_fn=_delta,
            target_cess=target_cess,
            tol=tol,
        )

        if next_beta <= current_beta:
            next_beta = min(beta_end, current_beta + 1e-5)
            candidate_log_weights = log_weights + _delta(next_beta)
            cess = _compute_cess_from_log_weights(candidate_log_weights)

        betas.append(next_beta)
        cess_values.append(cess)
        log_weight_history.append(candidate_log_weights.copy())

        log_weights = candidate_log_weights
        current_beta = next_beta

        if np.isclose(current_beta, beta_end, atol=1e-6):
            break

    if betas[-1] < beta_end:
        final_weights = log_weights + delta_log_weight_fn(current_beta, beta_end)
        final_cess = _compute_cess_from_log_weights(final_weights)
        if len(betas) == max_stages:
            betas[-1] = beta_end
            if cess_values:
                cess_values[-1] = final_cess
                log_weight_history[-1] = final_weights.copy()
            else:
                cess_values.append(final_cess)
                log_weight_history.append(final_weights.copy())
        else:
            betas.append(beta_end)
            cess_values.append(final_cess)
            log_weight_history.append(final_weights.copy())

    return BetaSchedule(
        betas=np.array(betas, dtype=np.float64),
        cess=np.array(cess_values, dtype=np.float64),
        log_weights=tuple(log_weight_history),
    )
