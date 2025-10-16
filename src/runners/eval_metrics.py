from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

import hydra
from omegaconf import DictConfig

from src.data.loader_manypeptides import ManyPeptidesDataset
from src.data.tica_utils import TICAProjector, fit_tica
from src.data.torsion_utils import compute_backbone_torsions
from src.energy.evaluator import OpenMMEnergyEvaluator, build_energy_evaluator
from src.metrics import energy_w2, tica_w2, torsion_w2


def _load_results(log_dir: Path) -> list[dict[str, Any]]:
    results_path = log_dir / "results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"results.json not found under {log_dir}")
    data = json.loads(results_path.read_text())
    return data.get("results", [])


def _group_records(dataset: ManyPeptidesDataset) -> Dict[str, Any]:
    return {record.sequence: record for record in dataset.records}


def _load_state(sequence_dir: Path) -> Optional[dict[str, np.ndarray]]:
    state_path = sequence_dir / "ais_state.npz"
    if not state_path.exists():
        return None
    with np.load(state_path) as state:
        energies = state["energies"]
        if "normalized_weights" in state.files:
            weights = state["normalized_weights"]
        elif "weights" in state.files:
            weights = state["weights"]
        else:
            weights = np.full(energies.shape[0], 1.0 / energies.shape[0], dtype=np.float64)
        return {
            "energies": energies,
            "weights": weights,
        }


def run(cfg: DictConfig) -> None:
    log_dir = Path(cfg.logging.log_dir)
    results = _load_results(log_dir)
    lengths = getattr(cfg.data, "lengths", None)
    dataset = ManyPeptidesDataset(root=cfg.data.root, split=cfg.data.split, lengths=lengths)
    record_map = _group_records(dataset)
    energy_evaluator = build_energy_evaluator(cfg.energy)

    summary: list[dict[str, Any]] = []
    reference_cache: Dict[str, np.ndarray] = {}
    tica_cache: Dict[str, Tuple[TICAProjector, np.ndarray]] = {}
    torsion_cache: Dict[str, np.ndarray] = {}

    metrics_cfg = getattr(cfg, "eval", None)
    metric_items = []
    if metrics_cfg is not None and hasattr(metrics_cfg, "metrics"):
        metric_items = metrics_cfg.metrics
    else:
        metric_items = [{"name": "energy_w2", "enabled": True}, {"name": "tica_w2", "enabled": True}, {"name": "torsion_w2", "enabled": True}]
    metric_flags = {item["name"]: item.get("enabled", True) for item in metric_items}

    for entry in results:
        sequence = entry["sequence"]
        sequence_dir = log_dir / sequence
        state = _load_state(sequence_dir)
        if state is None:
            continue
        record = record_map.get(sequence)
        if record is None:
            continue
        sample = dataset.load(record)

        ref_energies = reference_cache.get(sequence)
        if ref_energies is None:
            ref_energies = energy_evaluator.compute(sample, sample.positions)
            reference_cache[sequence] = ref_energies

        metrics: dict[str, Any] = {
            "sequence": sequence,
            "ess": entry.get("final_ess"),
        }

        if metric_flags.get("energy_w2", False):
            try:
                metrics["energy_w2"] = float(
                    energy_w2(state["energies"], ref_energies, weights_a=state["weights"])
                )
            except Exception:
                metrics["energy_w2"] = None

        positions_path = sequence_dir / "positions.npy"
        if positions_path.exists():
            ais_positions = np.load(positions_path)
        else:
            ais_positions = None

        if metric_flags.get("tica_w2", False) and ais_positions is not None:
            projector_entry = tica_cache.get(sequence)
            if projector_entry is None:
                projector = fit_tica(sample.positions, lag=int(cfg.eval.tics.get("lag_steps", 5)))
                ref_tica = projector.transform(sample.positions)
                tica_cache[sequence] = (projector, ref_tica)
                projector_entry = (projector, ref_tica)
            projector, ref_tica = projector_entry
            try:
                ais_tica = projector.transform(ais_positions)
                metrics["tica_w2"] = float(
                    tica_w2(ais_tica, ref_tica, weights_a=state["weights"], weights_b=None)
                )
            except Exception:
                metrics["tica_w2"] = None
        else:
            metrics.setdefault("tica_w2", None)

        topology_available = hasattr(energy_evaluator, "topology")
        if metric_flags.get("torsion_w2", False) and ais_positions is not None and topology_available:
            ref_torsions = torsion_cache.get(sequence)
            try:
                if ref_torsions is None:
                    topology = energy_evaluator.topology(sample)  # type: ignore[attr-defined]
                    ref_torsions = compute_backbone_torsions(topology, sample.positions)
                    torsion_cache[sequence] = ref_torsions
                ais_torsions = compute_backbone_torsions(energy_evaluator.topology(sample), ais_positions)  # type: ignore[attr-defined]
                if ais_torsions.size == 0 or ref_torsions.size == 0:
                    metrics["torsion_w2"] = None
                else:
                    metrics["torsion_w2"] = float(
                        torsion_w2(ais_torsions, ref_torsions, weights_a=state["weights"], weights_b=None)
                    )
            except Exception:
                metrics["torsion_w2"] = None
        else:
            metrics.setdefault("torsion_w2", None)

        summary.append(metrics)

    output = {"metrics": summary}
    output_path = log_dir / "metrics.json"
    output_path.write_text(json.dumps(output, indent=2))


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
