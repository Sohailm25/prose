from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cma")

from src.sampling.cma_search import CMAESConfig, optimize_schedule
from src.sampling.schedule_param import ScheduleParameterization


def test_cma_search_optimizes_simple_objective() -> None:
    target = np.array([0.0, 0.25, 1.0])
    parameterization = ScheduleParameterization(num_intervals=2)

    def objective(betas: np.ndarray) -> float:
        return float(np.sum((betas - target) ** 2))

    config = CMAESConfig(sigma0=0.1, max_iters=10, popsize=6, seed=7)
    result = optimize_schedule(parameterization, objective_fn=objective, config=config)

    assert result.betas.shape == target.shape
    assert np.allclose(result.betas, target, atol=5e-2)
