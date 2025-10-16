from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Protocol

import numpy as np

from src.data.loader_manypeptides import TrajectorySample


def _as_dict(cfg: Mapping[str, Any] | Any) -> Mapping[str, Any]:
    if hasattr(cfg, "items"):
        return cfg
    try:  # OmegaConf containers
        from omegaconf import DictConfig, OmegaConf  # type: ignore

        if isinstance(cfg, DictConfig):  # pragma: no cover - depends on OmegaConf
            return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
    except Exception:  # pragma: no cover - optional dependency absent
        pass
    try:
        return dict(cfg)
    except TypeError:
        return dict(vars(cfg))


class Proposal(Protocol):
    def sample(self, sample: TrajectorySample, num_samples: int, rng: np.random.Generator) -> "ProposalOutput":
        ...


@dataclass
class ProposalOutput:
    positions: np.ndarray
    log_q: np.ndarray
    velocities: Optional[np.ndarray] = None
    com_log_density: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ReplayProposal:
    def __init__(self, *, reuse_velocities: bool = True, log_q_value: float = 0.0) -> None:
        self.reuse_velocities = reuse_velocities
        self.log_q_value = float(log_q_value)

    def sample(self, sample: TrajectorySample, num_samples: int, rng: np.random.Generator) -> ProposalOutput:
        frames = sample.positions
        if frames.shape[0] == 0:
            raise ValueError("trajectory sample contains no frames")
        replace = frames.shape[0] < num_samples
        indices = rng.choice(frames.shape[0], size=num_samples, replace=replace)
        positions = frames[indices]
        velocities = sample.velocities[indices] if (self.reuse_velocities and sample.velocities is not None) else None
        log_q = np.full(num_samples, self.log_q_value, dtype=np.float64)
        metadata = {"indices": indices.tolist()}
        return ProposalOutput(positions=positions, velocities=velocities, log_q=log_q, metadata=metadata)


def _require_torch() -> Any:
    try:  # pragma: no cover - optional dependency
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ModuleNotFoundError("torch is required for TorchScript proposals") from exc
    return torch


class TorchScriptProposal:
    def __init__(
        self,
        checkpoint: Path,
        *,
        device: str = "cpu",
        sample_method: str = "sample",
        log_prob_method: str = "log_prob",
        sample_kwargs: Optional[Mapping[str, Any]] = None,
        log_prob_kwargs: Optional[Mapping[str, Any]] = None,
        com_key: Optional[str] = None,
    ) -> None:
        torch = _require_torch()
        self.device = device
        self._module = torch.jit.load(str(checkpoint), map_location=device)
        self._module.eval()
        self._sample_method = sample_method
        self._log_prob_method = log_prob_method
        self._sample_kwargs = dict(sample_kwargs or {})
        self._log_prob_kwargs = dict(log_prob_kwargs or {})
        self._com_key = com_key

    def sample(self, sample: TrajectorySample, num_samples: int, rng: np.random.Generator) -> ProposalOutput:
        torch = _require_torch()
        torch.manual_seed(int(rng.integers(0, 2**32 - 1)))
        method = getattr(self._module, self._sample_method)
        call_kwargs = dict(self._sample_kwargs)
        call_kwargs.setdefault("num_samples", num_samples)
        call_kwargs.setdefault("sequence", sample.sequence)

        with torch.no_grad():
            outputs = method(**call_kwargs)

        positions = outputs.get("positions")
        if positions is None:
            raise ValueError("TorchScript proposal must return 'positions'")
        if isinstance(positions, torch.Tensor):
            positions_np = positions.detach().cpu().numpy()
        else:
            positions_np = np.asarray(positions)
        positions_np = np.asarray(positions_np, dtype=np.float32)

        log_q = outputs.get("log_q")
        if log_q is None:
            log_prob_fn = getattr(self._module, self._log_prob_method)
            lp_kwargs = dict(self._log_prob_kwargs)
            lp_kwargs.setdefault("sequence", sample.sequence)
            with torch.no_grad():
                logits = log_prob_fn(torch.as_tensor(positions_np, device=self.device), **lp_kwargs)
            log_q_np = logits.detach().cpu().numpy()
        elif isinstance(log_q, torch.Tensor):
            log_q_np = log_q.detach().cpu().numpy()
        else:
            log_q_np = np.asarray(log_q)
        log_q_np = np.asarray(log_q_np, dtype=np.float64).reshape(-1)
        if log_q_np.shape[0] != num_samples:
            raise ValueError("log_q output must have length equal to num_samples")

        com_density = None
        if self._com_key and self._com_key in outputs:
            com = outputs[self._com_key]
            if isinstance(com, torch.Tensor):
                com_density = com.detach().cpu().numpy()
            else:
                com_density = np.asarray(com)

        metadata: Dict[str, Any] = {}
        for key, value in outputs.items():
            if key in {"positions", "log_q", self._com_key}:
                continue
            if isinstance(value, torch.Tensor):
                metadata[key] = value.detach().cpu().numpy()
            else:
                metadata[key] = value
        return ProposalOutput(positions=positions_np, log_q=log_q_np, com_log_density=com_density, metadata=metadata)


def _load_builder(builder_path: str) -> Any:
    module_path, _, attr = builder_path.rpartition(".")
    if not module_path:
        raise ValueError("builder path must include module and attribute")
    module = importlib.import_module(module_path)
    try:
        return getattr(module, attr)
    except AttributeError as exc:
        raise AttributeError(f"builder '{builder_path}' not found") from exc


def build_proposal(cfg: Mapping[str, Any]) -> Proposal:
    params = _as_dict(cfg)
    kind = params.get("kind")
    if kind == "replay":
        return ReplayProposal(
            reuse_velocities=bool(params.get("reuse_velocities", True)),
            log_q_value=float(params.get("log_q_value", 0.0)),
        )
    if kind == "torchscript":
        checkpoint = Path(params["checkpoint"])
        if not checkpoint.exists():
            raise FileNotFoundError(f"TorchScript checkpoint not found: {checkpoint}")
        return TorchScriptProposal(
            checkpoint=checkpoint,
            device=params.get("device", "cpu"),
            sample_method=params.get("sample_method", "sample"),
            log_prob_method=params.get("log_prob_method", "log_prob"),
            sample_kwargs=params.get("sample_kwargs"),
            log_prob_kwargs=params.get("log_prob_kwargs"),
            com_key=params.get("com_key"),
        )
    if kind == "builder":
        builder_path = params.get("builder")
        if not builder_path:
            raise ValueError("builder kind requires 'builder' attribute")
        builder = _load_builder(builder_path)
        instance = builder(**params.get("builder_kwargs", {}))
        if not hasattr(instance, "sample"):
            raise TypeError("builder must return an object with a 'sample' method")
        return instance
    raise ValueError(f"unknown proposal kind: {kind}")
