from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

OmegaConf = pytest.importorskip("omegaconf").OmegaConf

from src.runners import run_pipeline


class DummySample:
    def __init__(self) -> None:
        self.sequence = "TEST"
        self.positions = np.zeros((4, 3, 3), dtype=np.float32)
        self.velocities = np.zeros_like(self.positions)
        self.tica_projection = np.zeros((4, 2))
        self.tica_mean = np.zeros(2)
        self.tica_dim = 2
        self.source_path = Path("dummy.npz")
        self.split = "test"
        self.metadata = {"source_path": self.source_path, "split": self.split}


class DummyRecord:
    sequence = "TEST"
    path = Path("dummy.npz")


class DummyDataset:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.records = [DummyRecord()]

    def __len__(self) -> int:
        return len(self.records)

    def load(self, record: object) -> DummySample:
        return DummySample()


def test_pipeline_runs_full_flow(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = OmegaConf.create(
        {
            "seed": 123,
            "deterministic": True,
            "experiments": {
                "name": "base",
                "max_systems": 1,
                "sampler": {
                    "num_samples": 32,
                    "clip_fraction": 0.0,
                    "schedule": {"kind": "geometric", "stages": 4, "gamma": 1.0},
                    "adaptive": {"target_cess": 0.7, "max_stages": 8},
                },
                "logging": {"save_particles": True, "save_metadata": True},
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
            },
            "eval": {"metrics": [{"name": "energy_w2", "enabled": True}]},
        }
    )

    monkeypatch.setattr(run_pipeline.run_ais, "ManyPeptidesDataset", DummyDataset)
    monkeypatch.setattr(run_pipeline.run_ais, "setup_wandb", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_pipeline.run_ais, "teardown_wandb", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_pipeline.eval_metrics, "ManyPeptidesDataset", DummyDataset)

    run_pipeline.run(cfg)

    log_dir = Path(cfg.logging.log_dir)
    assert (log_dir / "results.json").exists()
    assert (log_dir / "metrics.json").exists()
