from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.sampling.moves import langevin_step, mala_step


def _quadratic_potential(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (x.view(x.shape[0], -1) ** 2).sum(dim=1)


def _quadratic_grad(x: torch.Tensor) -> torch.Tensor:
    return x


def test_langevin_step_reproducible_with_generator() -> None:
    positions = torch.zeros(5, 1)
    generator = torch.Generator().manual_seed(123)
    updated = langevin_step(
        positions,
        grad_potential_fn=_quadratic_grad,
        beta=1.0,
        step_size=0.1,
        generator=generator,
    )
    generator2 = torch.Generator().manual_seed(123)
    repeated = langevin_step(
        positions,
        grad_potential_fn=_quadratic_grad,
        beta=1.0,
        step_size=0.1,
        generator=generator2,
    )
    assert torch.allclose(updated, repeated)


def test_mala_step_accepts_for_quadratic() -> None:
    positions = torch.zeros(8, 1)
    generator = torch.Generator().manual_seed(321)
    new_positions, accepted = mala_step(
        positions,
        potential_fn=_quadratic_potential,
        grad_potential_fn=_quadratic_grad,
        beta=1.0,
        step_size=0.05,
        generator=generator,
    )
    assert new_positions.shape == positions.shape
    assert accepted.shape == (positions.shape[0],)
    # With small step size at least one move should be accepted.
    assert torch.any(accepted)
