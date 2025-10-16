from __future__ import annotations

import numpy as np
from typing import Optional

try:
    import ot  # type: ignore
except ImportError:  # pragma: no cover
    ot = None


class POTUnavailableError(RuntimeError):
    """Raised when POT is not available for Wasserstein computations."""


def _require_ot() -> None:
    if ot is None:
        raise POTUnavailableError("POT (ot) is required for Wasserstein computations.")


def _uniform_weights(n: int) -> np.ndarray:
    if n <= 0:
        raise ValueError("number of samples must be positive")
    return np.full(n, 1.0 / n, dtype=np.float64)


def _validate_weights(weights: Optional[np.ndarray], size: int) -> Optional[np.ndarray]:
    if weights is None:
        return None
    arr = np.asarray(weights, dtype=np.float64).reshape(-1)
    if arr.shape[0] != size:
        raise ValueError("weights must match the number of samples")
    if np.any(arr < 0.0):
        raise ValueError("weights must be non-negative")
    total = arr.sum()
    if total <= 0.0:
        raise ValueError("weights must sum to a positive value")
    return arr / total


def energy_w2(
    energies_a: np.ndarray,
    energies_b: np.ndarray,
    *,
    weights_a: Optional[np.ndarray] = None,
    weights_b: Optional[np.ndarray] = None,
) -> float:
    _require_ot()
    a = np.asarray(energies_a, dtype=np.float64).ravel()
    b = np.asarray(energies_b, dtype=np.float64).ravel()
    wa = _validate_weights(weights_a, len(a))
    wb = _validate_weights(weights_b, len(b))
    if wa is None:
        wa = _uniform_weights(len(a))
    if wb is None:
        wb = _uniform_weights(len(b))
    return float(ot.wasserstein_1d(a, b, wa, wb))


def tica_w2(
    projections_a: np.ndarray,
    projections_b: np.ndarray,
    *,
    weights_a: Optional[np.ndarray] = None,
    weights_b: Optional[np.ndarray] = None,
) -> float:
    _require_ot()
    a = np.asarray(projections_a, dtype=np.float64)
    b = np.asarray(projections_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("TICA projections must be 2D arrays")
    wa = _validate_weights(weights_a, len(a))
    wb = _validate_weights(weights_b, len(b))
    if wa is None:
        wa = _uniform_weights(len(a))
    if wb is None:
        wb = _uniform_weights(len(b))
    cost = ot.dist(a, b, metric="sqeuclidean")
    return float(ot.emd2(wa, wb, cost))


def torsion_w2(
    dihedrals_a: np.ndarray,
    dihedrals_b: np.ndarray,
    *,
    weights_a: Optional[np.ndarray] = None,
    weights_b: Optional[np.ndarray] = None,
) -> float:
    _require_ot()
    a = np.asarray(dihedrals_a, dtype=np.float64)
    b = np.asarray(dihedrals_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Dihedral angles must be 2D arrays")
    wa = _validate_weights(weights_a, len(a))
    wb = _validate_weights(weights_b, len(b))
    if wa is None:
        wa = _uniform_weights(len(a))
    if wb is None:
        wb = _uniform_weights(len(b))
    diff = np.abs(a[:, None, :] - b[None, :, :])
    wrapped = np.minimum(diff, 2 * np.pi - diff)
    cost = np.sum(wrapped**2, axis=-1)
    return float(ot.emd2(wa, wb, cost))
