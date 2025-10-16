from __future__ import annotations

import numpy as np

from src.sampling.ais import run_ais


def test_run_ais_matches_closed_form_weights() -> None:
    energies = np.array([0.0, 1.0, 2.0])
    log_q = np.zeros_like(energies)
    schedule = np.array([0.0, 0.5, 1.0])

    result = run_ais(energies=energies, log_q=log_q, schedule=schedule)

    expected_log_weights = -energies
    assert np.allclose(result.log_weights, expected_log_weights)
    expected_weights = np.exp(-energies)
    expected_weights /= expected_weights.sum()
    assert np.allclose(result.normalized_weights, expected_weights)
    assert np.isclose(result.final_ess, result.ess_history[-1])
    assert len(result.log_weights_history) == len(schedule) - 1
