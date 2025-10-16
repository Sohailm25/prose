from __future__ import annotations

import os
import random
import warnings

import numpy as np
import torch


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs.

    Parameters
    ----------
    seed:
        Base seed applied across libraries.
    deterministic:
        If true, enforce deterministic algorithms in PyTorch where possible.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    try:
        torch.use_deterministic_algorithms(deterministic)
    except Exception as exc:  # pragma: no cover - limited to older torch versions
        warnings.warn(f"Failed to configure deterministic algorithms: {exc}", RuntimeWarning)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
