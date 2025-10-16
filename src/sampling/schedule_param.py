from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _inverse_softplus(y: np.ndarray) -> np.ndarray:
    if np.any(y <= 0.0):
        raise ValueError("softplus inverse expects strictly positive inputs")
    return np.log(np.expm1(y))


@dataclass
class ScheduleParameterization:
    """Monotone parameterisation for beta schedules on [0, 1].

    The parameter vector has length ``num_intervals`` and is mapped via ``softplus`` and
    normalisation to a strictly increasing schedule with fixed endpoints.
    """

    num_intervals: int
    min_delta: float = 1e-6

    def __post_init__(self) -> None:
        if self.num_intervals < 1:
            raise ValueError("num_intervals must be >= 1")
        if self.min_delta <= 0.0:
            raise ValueError("min_delta must be positive")

    @property
    def num_stages(self) -> int:
        return self.num_intervals + 1

    def uniform_betas(self) -> np.ndarray:
        return np.linspace(0.0, 1.0, self.num_stages, dtype=np.float64)

    def to_betas(self, params: Sequence[float]) -> np.ndarray:
        params_arr = np.asarray(params, dtype=np.float64)
        if params_arr.shape != (self.num_intervals,):
            raise ValueError(f"params must have shape ({self.num_intervals},)")
        positive = _softplus(params_arr) + self.min_delta
        weights = positive / np.sum(positive)
        betas = np.concatenate(([0.0], np.cumsum(weights)))
        betas[-1] = 1.0
        return betas

    def from_betas(self, betas: Sequence[float]) -> np.ndarray:
        betas_arr = np.asarray(betas, dtype=np.float64)
        if betas_arr.ndim != 1 or betas_arr.size != self.num_stages:
            raise ValueError(f"betas must have length {self.num_stages}")
        if not np.isclose(betas_arr[0], 0.0):
            raise ValueError("beta schedules must start at 0")
        if not np.isclose(betas_arr[-1], 1.0):
            raise ValueError("beta schedules must end at 1")
        increments = np.diff(betas_arr)
        if np.any(increments <= 0.0):
            raise ValueError("beta schedule must be strictly increasing")
        normalized = increments / np.sum(increments)
        if np.any(normalized <= self.min_delta):
            raise ValueError("beta increments too small for configured min_delta")
        raw = normalized - self.min_delta
        return _inverse_softplus(raw)

    def initial_parameters(self) -> np.ndarray:
        return self.from_betas(self.uniform_betas())
