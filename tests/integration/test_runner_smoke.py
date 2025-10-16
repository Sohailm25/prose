from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

OmegaConf = pytest.importorskip("omegaconf").OmegaConf

from src.runners import run_ais


class DummySample:
    def __init__(self) -> None:
        self.sequence = "TEST"
        self.positions = np.zeros((4, 3, 3), dtype=np.float32)
        self.velocities = np.zeros_like(self.positions)
        self.split = "test"
        self.source_path = Path("dummy.npz")


class DummyDataset:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.records = [object()]

    def __len__(self) -> int:
        return len(self.records)

    def load(self, record: object) -> DummySample:
        return DummySample()


def test_run_ais_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = OmegaConf.create(
        {
            "seed": 123,
            "deterministic": True,
            "experiments": {
                "name": "base",
                "max_systems": 1,
                "sampler": {
                    "num_samples": 128,
                    "clip_fraction": 0.0,
                    "schedule": {"kind": "geometric", "stages": 4, "gamma": 1.0},
                    "adaptive": {"target_cess": 0.7, "max_stages": 8},
                },
            },
            "data": {"root": str(tmp_path / "data"), "split": "test"},
            "model": {"kind": "replay"},
            "energy": {"kind": "dummy", "scale": 0.0},
            "logging": {
                "enabled": False,
                "entity": None,
                "project": "unit-test",
                "group": None,
                "job_type": "test",
                "mode": "disabled",
                "log_artifacts": False,
                "tags": ["unit"],
                "log_dir": str(tmp_path / "logs"),
                "save_particles": True,
            },
        }
    )

    monkeypatch.setattr(run_ais, "ManyPeptidesDataset", DummyDataset)
    monkeypatch.setattr(run_ais, "setup_wandb", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_ais, "teardown_wandb", lambda *args, **kwargs: None)

    run_ais.run(cfg)

    log_dir = Path(cfg.logging.log_dir)
    log_file = log_dir / "run.log"
    results_file = log_dir / "results.json"
    assert log_file.exists()
    assert results_file.exists()
    with np.load(log_dir / "TEST" / "ais_state.npz") as state:
        assert "log_q" in state
        assert "energies" in state
    positions_path = log_dir / "TEST" / "positions.npy"
    assert positions_path.exists()
    metadata_path = log_dir / "TEST" / "proposal_metadata.json"
    assert metadata_path.exists()
