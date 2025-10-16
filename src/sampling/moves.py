from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

try:  # pragma: no cover - optional dependency validated via dedicated tests
    import torch
    from torch import Tensor
except ImportError:  # pragma: no cover
    torch = None
    Tensor = None  # type: ignore[assignment]


def _require_torch() -> None:
    if torch is None:  # pragma: no cover - guarded by importorskip in tests
        raise ModuleNotFoundError("torch is required for Langevin move kernels")


def _ensure_batch_first(x: "Tensor") -> "Tensor":
    if x.dim() == 0:
        raise ValueError("positions must have at least one dimension for the batch axis")
    return x


def _gaussian_log_pdf(x: "Tensor", mean: "Tensor", step_size: float) -> "Tensor":
    diff = x - mean
    flat = diff.view(diff.shape[0], -1)
    quad = (flat**2).sum(dim=1)
    dim = flat.shape[1]
    return -0.5 * (quad / step_size + dim * math.log(2.0 * math.pi * step_size))


def langevin_step(
    positions: Tensor,
    grad_potential_fn: Callable[[Tensor], Tensor],
    *,
    beta: float,
    step_size: float,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Perform one underdamped Langevin step without accept/reject."""
    _require_torch()
    if step_size <= 0.0:
        raise ValueError("step_size must be positive")
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    positions = _ensure_batch_first(positions)
    grad = grad_potential_fn(positions)
    if generator is not None:
        try:
            noise = torch.randn_like(positions, generator=generator)
        except TypeError:  # pragma: no cover - torch builds lacking generator kwarg
            state = torch.get_rng_state()
            try:
                torch.manual_seed(int(generator.initial_seed()))
                noise = torch.randn_like(positions)
            finally:
                torch.set_rng_state(state)
    else:
        noise = torch.randn_like(positions)
    drift = -0.5 * step_size * beta * grad
    diffusion = math.sqrt(step_size) * noise
    return positions + drift + diffusion


def mala_step(
    positions: Tensor,
    potential_fn: Callable[[Tensor], Tensor],
    grad_potential_fn: Callable[[Tensor], Tensor],
    *,
    beta: float,
    step_size: float,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor]:
    """Metropolis-adjusted Langevin algorithm (MALA) step."""
    _require_torch()
    if step_size <= 0.0:
        raise ValueError("step_size must be positive")
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    positions = _ensure_batch_first(positions)
    grad_current = grad_potential_fn(positions)
    if generator is not None:
        try:
            noise = torch.randn_like(positions, generator=generator)
        except TypeError:  # pragma: no cover - torch builds lacking generator kwarg
            state = torch.get_rng_state()
            try:
                torch.manual_seed(int(generator.initial_seed()))
                noise = torch.randn_like(positions)
            finally:
                torch.set_rng_state(state)
    else:
        noise = torch.randn_like(positions)
    mean_forward = positions - 0.5 * step_size * beta * grad_current
    proposal = mean_forward + math.sqrt(step_size) * noise

    grad_proposal = grad_potential_fn(proposal)
    mean_backward = proposal - 0.5 * step_size * beta * grad_proposal

    potential_current = potential_fn(positions)
    potential_proposal = potential_fn(proposal)

    log_target_ratio = -beta * (potential_proposal - potential_current)
    log_q_backward = _gaussian_log_pdf(positions, mean_backward, step_size)
    log_q_forward = _gaussian_log_pdf(proposal, mean_forward, step_size)
    log_acceptance = log_target_ratio + (log_q_backward - log_q_forward)

    uniform = torch.rand(positions.shape[0], device=positions.device, generator=generator)
    accept = torch.log(uniform) < torch.clamp(log_acceptance, max=0.0)
    view_shape = (-1,) + (1,) * (positions.dim() - 1)
    next_positions = torch.where(accept.view(view_shape), proposal, positions)
    return next_positions, accept
