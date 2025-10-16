from __future__ import annotations

import random

import pytest
import numpy as np

torch = pytest.importorskip("torch")

from src.utils import seeding


def test_seed_everything_sets_deterministic_generators() -> None:
    seed = 1234
    seeding.seed_everything(seed, deterministic=True)

    random_values = [random.random() for _ in range(3)]
    np_values = np.random.rand(3)
    torch_values = torch.rand(3)

    seeding.seed_everything(seed, deterministic=True)

    assert random_values == [random.random() for _ in range(3)]
    np.testing.assert_allclose(np_values, np.random.rand(3))
    torch.testing.assert_close(torch_values, torch.rand(3))


@pytest.mark.parametrize("deterministic", [True, False])
def test_seed_everything_sets_env_vars(monkeypatch: pytest.MonkeyPatch, deterministic: bool) -> None:
    import os

    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    seeding.seed_everything(99, deterministic=deterministic)
    assert os.environ["PYTHONHASHSEED"] == "99"
