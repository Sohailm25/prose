from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.loader_manypeptides import TrajectorySample
from src.models.proposal import ReplayProposal, TorchScriptProposal, build_proposal


def _sample() -> TrajectorySample:
    positions = np.zeros((10, 2, 3), dtype=np.float32)
    velocities = np.zeros_like(positions)
    return TrajectorySample(
        sequence="AA",
        positions=positions,
        velocities=velocities,
        tica_projection=np.zeros((10, 2)),
        tica_mean=np.zeros(2),
        tica_dim=2,
        source_path=Path("dummy.npz"),
        split="test",
    )


def test_replay_proposal_samples_frames() -> None:
    proposal = ReplayProposal()
    sample = _sample()
    rng = np.random.default_rng(0)
    output = proposal.sample(sample, num_samples=16, rng=rng)
    assert output.positions.shape == (16, 2, 3)
    assert output.log_q.shape == (16,)


def test_build_proposal_replay_config() -> None:
    cfg = {"kind": "replay", "log_q_value": -1.0}
    proposal = build_proposal(cfg)
    assert isinstance(proposal, ReplayProposal)


def _make_torchscript_module(tmp_path: Path, with_log: bool = True) -> Path:
    torch = pytest.importorskip("torch")

    class DummyModule(torch.nn.Module):
        def __init__(self, include_log: bool):
            super().__init__()
            self.with_log = torch.jit.Attribute(include_log, bool)

        def forward(self):  # pragma: no cover - unused
            return None

        @torch.jit.export
        def sample(self, num_samples: int, sequence: str):
            positions = torch.full((num_samples, 2, 3), fill_value=1.0)
            outputs = {"positions": positions}
            if self.with_log:
                outputs["log_q"] = torch.zeros(num_samples)
            return outputs

        @torch.jit.export
        def log_prob(self, positions: torch.Tensor, sequence: str):
            return torch.zeros(positions.shape[0])

    module = torch.jit.script(DummyModule(include_log=with_log))
    checkpoint = tmp_path / "dummy.pt"
    module.save(str(checkpoint))
    return checkpoint


def test_torchscript_proposal_handles_embedded_log(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    checkpoint = _make_torchscript_module(tmp_path, with_log=True)
    proposal = TorchScriptProposal(checkpoint=checkpoint, device="cpu")
    sample = _sample()
    output = proposal.sample(sample, num_samples=3, rng=np.random.default_rng(0))
    assert output.positions.shape == (3, 2, 3)
    assert np.allclose(output.positions, 1.0)
    assert np.all(output.log_q == 0.0)


def test_torchscript_proposal_falls_back_to_log_prob(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    checkpoint = _make_torchscript_module(tmp_path, with_log=False)
    proposal = TorchScriptProposal(checkpoint=checkpoint, device="cpu")
    sample = _sample()
    output = proposal.sample(sample, num_samples=2, rng=np.random.default_rng(1))
    assert output.log_q.shape == (2,)
