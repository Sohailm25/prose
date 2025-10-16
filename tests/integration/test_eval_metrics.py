from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("hydra")

from src.runners import eval_metrics


class DummySample:
    def __init__(self):
        self.sequence = "TEST"
        self.positions = np.ones((4, 3, 3), dtype=np.float32)
        self.velocities = np.zeros_like(self.positions)
        self.tica_projection = np.zeros((4, 2))
        self.tica_mean = np.zeros(2)
        self.tica_dim = 2
        self.split = "test"
        self.source_path = Path("dummy.npz")
        self.metadata = {"source_path": self.source_path, "split": "test"}


class DummyDataset:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.records = [DummyRecord()]

    def load(self, record: Any) -> DummySample:
        return DummySample()


class DummyRecord:
    sequence = "TEST"


def test_eval_metrics_writes_metrics_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    (log_dir / "TEST").mkdir(parents=True)
    np.savez(
        log_dir / "TEST" / "ais_state.npz",
        energies=np.array([0.0, 0.0]),
        normalized_weights=np.array([0.6, 0.4]),
    )
    (log_dir / "results.json").write_text(json.dumps({"results": [{"sequence": "TEST", "final_ess": 0.5}]}))

    from types import SimpleNamespace

    cfg = SimpleNamespace(
        data=SimpleNamespace(root=str(tmp_path / "data"), split="test"),
        energy={"kind": "dummy", "scale": 1.0},
        logging=SimpleNamespace(log_dir=str(log_dir)),
        eval=SimpleNamespace(metrics=[{"name": "energy_w2", "enabled": True}])
    )

    monkeypatch.setattr(eval_metrics, "ManyPeptidesDataset", DummyDataset)

    eval_metrics.run(cfg)  # type: ignore[arg-type]

    metrics_path = log_dir / "metrics.json"
    assert metrics_path.exists()
    data = json.loads(metrics_path.read_text())
    assert data["metrics"][0]["sequence"] == "TEST"
