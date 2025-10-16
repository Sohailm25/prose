from __future__ import annotations

import numpy as np

from src.sampling.schedule_param import ScheduleParameterization


def test_schedule_parameterization_monotone() -> None:
    param = ScheduleParameterization(num_intervals=4)
    params = np.array([0.0, 0.5, -1.0, 1.5])
    betas = param.to_betas(params)
    assert np.isclose(betas[0], 0.0)
    assert np.isclose(betas[-1], 1.0)
    assert np.all(np.diff(betas) > 0.0)


def test_schedule_parameterization_roundtrip() -> None:
    target_betas = np.array([0.0, 0.2, 0.4, 0.7, 1.0])
    param = ScheduleParameterization(num_intervals=len(target_betas) - 1)
    params = param.from_betas(target_betas)
    recovered = param.to_betas(params)
    assert np.allclose(recovered, target_betas, atol=1e-6)


def test_schedule_parameterization_initial_parameters_uniform() -> None:
    param = ScheduleParameterization(num_intervals=3)
    params0 = param.initial_parameters()
    betas = param.to_betas(params0)
    assert np.allclose(betas, np.linspace(0.0, 1.0, 4), atol=1e-6)
