from __future__ import annotations

import numpy as np
import pytest

import src.metrics.wasserstein as w


def test_energy_functions_raise_without_pot(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(w, "ot", None)
    with pytest.raises(w.POTUnavailableError):
        w.energy_w2(np.array([0.0]), np.array([0.0]))
    with pytest.raises(w.POTUnavailableError):
        w.tica_w2(np.zeros((1, 2)), np.zeros((1, 2)))
    with pytest.raises(w.POTUnavailableError):
        w.torsion_w2(np.zeros((1, 2)), np.zeros((1, 2)))


@pytest.mark.skipif(w.ot is None, reason="POT not installed")
def test_energy_w2_matches_manual() -> None:
    a = np.array([0.0, 1.0])
    b = np.array([1.0, 2.0])
    distance = w.energy_w2(a, b)
    expected = w.ot.wasserstein_1d(a, b)
    assert distance == pytest.approx(expected)


@pytest.mark.skipif(w.ot is None, reason="POT not installed")
def test_energy_w2_respects_weights() -> None:
    a = np.array([0.0, 2.0])
    b = np.array([1.0, 3.0])
    weights = np.array([0.1, 0.9])
    distance = w.energy_w2(a, b, weights_a=weights, weights_b=weights)
    expected = w.ot.wasserstein_1d(a, b, weights, weights)
    assert distance == pytest.approx(expected)


@pytest.mark.skipif(w.ot is None, reason="POT not installed")
def test_tica_w2_nonnegative() -> None:
    a = np.array([[0.0, 0.0], [1.0, 1.0]])
    b = np.array([[1.0, 1.0], [2.0, 2.0]])
    value = w.tica_w2(a, b)
    assert value >= 0.0


@pytest.mark.skipif(w.ot is None, reason="POT not installed")
def test_torsion_w2_wraps_angles() -> None:
    a = np.array([[0.0, 0.0]])
    b = np.array([[2 * np.pi - 0.1, 0.1]])
    value = w.torsion_w2(a, b)
    assert value == pytest.approx(0.1**2 + 0.1**2)
