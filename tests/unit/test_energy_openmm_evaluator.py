from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openmm")

from src.data.loader_manypeptides import ManyPeptidesDataset
from src.energy.evaluator import OpenMMEnergyEvaluator


def _manual_energies(evaluator: OpenMMEnergyEvaluator, sample, frames: np.ndarray) -> np.ndarray:
    context = evaluator._context  # type: ignore[attr-defined]
    pdb_path = evaluator._ensure_pdb(sample.sequence, sample.split)  # type: ignore[attr-defined]
    pdb = context._app.PDBFile(str(pdb_path))
    simulation = context.create_simulation(pdb.topology)
    unit = context._unit

    energies = []
    for frame in frames:
        energy = context.compute_potential_energy(simulation, unit.nanometer * frame)
        energies.append(energy.value_in_unit(unit.kilojoule_per_mole))
    return np.asarray(energies, dtype=np.float64)


def test_openmm_energy_evaluator_matches_manual(tmp_path: Path) -> None:
    dataset = ManyPeptidesDataset(root=Path("data/raw"), split="test", lengths=[4])
    sample = dataset.load(dataset.records[0])
    evaluator = OpenMMEnergyEvaluator(dataset_root=Path("data/raw"), cache_dir=tmp_path / "pdb_cache")

    frames = sample.positions[:3]
    energies = evaluator.compute(sample, frames)
    manual = _manual_energies(evaluator, sample, frames)
    np.testing.assert_allclose(energies, manual, rtol=1e-5, atol=1e-5)


def test_openmm_energy_evaluator_reuses_cache(tmp_path: Path) -> None:
    dataset = ManyPeptidesDataset(root=Path("data/raw"), split="test", lengths=[4])
    sample = dataset.load(dataset.records[0])
    evaluator = OpenMMEnergyEvaluator(dataset_root=Path("data/raw"), cache_dir=tmp_path / "pdb_cache")

    first = evaluator.compute(sample, sample.positions[:2])
    second = evaluator.compute(sample, sample.positions[2:4])

    assert first.shape == (2,)
    assert second.shape == (2,)
    cache_file = tmp_path / "pdb_cache" / sample.split / f"{sample.sequence}.pdb"
    assert cache_file.exists()
