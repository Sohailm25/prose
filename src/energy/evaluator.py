from __future__ import annotations

import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from src.data.loader_manypeptides import TrajectorySample
from src.energy.openmm_context import OpenMMConfig, OpenMMEnergyContext


class EnergyEvaluator:
    def compute(self, sample: TrajectorySample, positions: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class DummyEnergyEvaluator(EnergyEvaluator):
    scale: float = 1.0

    def compute(self, sample: TrajectorySample, positions: np.ndarray) -> np.ndarray:
        del sample
        arr = np.asarray(positions, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError("positions must be of shape (N, atoms, 3)")
        return self.scale * np.sum(arr**2, axis=(1, 2))


class OpenMMEnergyEvaluator(EnergyEvaluator):
    def __init__(
        self,
        *,
        dataset_root: Path | str,
        cache_dir: Optional[Path | str] = None,
        config: Optional[OpenMMConfig] = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.pdb_root = self.dataset_root / "pdb_tarfiles"
        if not self.pdb_root.exists():
            raise FileNotFoundError(f"PDB tarfiles not found under {self.pdb_root}")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.dataset_root / "cache" / "pdb"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._context = OpenMMEnergyContext(config=config)
        self._simulations: Dict[Tuple[str, str], Any] = {}

    def compute(self, sample: TrajectorySample, positions: np.ndarray) -> np.ndarray:
        arr = np.asarray(positions, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError("positions must be of shape (N, atoms, 3)")
        simulation = self._get_simulation(sample)
        energies = []
        unit = self._context._unit
        for frame in arr:
            unit_positions = unit.nanometer * frame
            energy = self._context.compute_potential_energy(simulation, unit_positions)
            energies.append(energy.value_in_unit(unit.kilojoule_per_mole))
        return np.asarray(energies, dtype=np.float64)

    def _get_simulation(self, sample: TrajectorySample):
        key = (sample.sequence, sample.split)
        simulation = self._simulations.get(key)
        if simulation is not None:
            return simulation

        pdb_path = self._ensure_pdb(sample.sequence, sample.split)
        pdb = self._context._app.PDBFile(str(pdb_path))
        simulation = self._context.create_simulation(pdb.topology)
        self._simulations[key] = simulation
        return simulation

    def _ensure_pdb(self, sequence: str, split: str) -> Path:
        split_dir = self.cache_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        cache_path = split_dir / f"{sequence}.pdb"
        if cache_path.exists():
            return cache_path

        tar_path = self.pdb_root / f"{split}.tar"
        if not tar_path.exists():
            raise FileNotFoundError(f"PDB archive not found: {tar_path}")

        member_name = f"{split}/{sequence}.pdb"
        with tarfile.open(tar_path, "r") as tar:
            try:
                member = tar.getmember(member_name)
            except KeyError as exc:
                raise FileNotFoundError(f"PDB {member_name} not found in {tar_path}") from exc
            extracted = tar.extractfile(member)
            if extracted is None:
                raise FileNotFoundError(f"Failed to extract {member_name} from {tar_path}")
            with open(cache_path, "wb") as handle:
                handle.write(extracted.read())
        return cache_path

    def topology(self, sample: TrajectorySample):
        pdb_path = self._ensure_pdb(sample.sequence, sample.split)
        pdb = self._context._app.PDBFile(str(pdb_path))
        return pdb.topology


def build_energy_evaluator(cfg: Mapping[str, Any]) -> EnergyEvaluator:
    kind = cfg.get("kind")
    if kind == "dummy":
        return DummyEnergyEvaluator(scale=float(cfg.get("scale", 1.0)))
    if kind == "openmm":
        dataset_root = cfg.get("dataset_root") or cfg.get("root")
        if dataset_root is None:
            raise ValueError("OpenMM energy evaluator requires 'dataset_root'")
        config_data = cfg.get("config")
        config_obj = OpenMMConfig(**config_data) if config_data is not None else None
        return OpenMMEnergyEvaluator(
            dataset_root=dataset_root,
            cache_dir=cfg.get("cache_dir"),
            config=config_obj,
        )
    raise ValueError(f"unknown energy evaluator kind: {kind}")
