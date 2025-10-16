from __future__ import annotations

import numpy as np


def kish_ess(weights: np.ndarray) -> float:
    """Compute the Kish effective sample size ratio ESS/N.

    Parameters
    ----------
    weights:
        Importance weights (need not be normalized). Supports any shape that can be flattened.

    Returns
    -------
    float
        ESS divided by the number of particles (i.e., in the range (0, 1]).
    """
    flat = np.asarray(weights, dtype=np.float64).ravel()
    if flat.size == 0:
        raise ValueError("weights must contain at least one element")
    if not np.all(np.isfinite(flat)):
        raise ValueError("weights must be finite")
    total = np.sum(flat)
    if total <= 0.0:
        raise ValueError("sum of weights must be positive")
    normalized = flat / total
    ess = 1.0 / np.sum(normalized**2)
    return ess / float(flat.size)
