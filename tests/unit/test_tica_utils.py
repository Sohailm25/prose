from __future__ import annotations

import numpy as np
import pytest

from src.data.tica_utils import TICAProjector, fit_tica


def _generate_linear_motion(frames: int = 50, atoms: int = 2) -> np.ndarray:
    t = np.linspace(0, 1, frames)
    base = np.stack([t, -t, np.zeros_like(t)], axis=1)
    positions = np.tile(base[:, None, :], (1, atoms, 1))
    positions += np.random.normal(scale=1e-3, size=positions.shape)
    return positions


def test_fit_tica_returns_projector() -> None:
    positions = _generate_linear_motion()
    projector = fit_tica(positions, lag=2, n_components=1)
    assert isinstance(projector, TICAProjector)
    transformed = projector.transform(positions)
    assert transformed.shape[0] == positions.shape[0]
    assert transformed.shape[1] == 1


def test_fit_tica_requires_sufficient_frames() -> None:
    with pytest.raises(ValueError):
        fit_tica(np.zeros((2, 3, 3)), lag=2)
