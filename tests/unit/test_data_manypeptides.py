from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.loader_manypeptides import ManyPeptidesDataset, prepare_cache_directory


def _write_dummy_npz(path: Path, sequence: str, length: int) -> None:
    atoms = length * 10
    positions = np.zeros((5, atoms, 3), dtype=np.float32)
    velocities = np.ones((5, atoms, 3), dtype=np.float32)
    tica_projection = np.zeros((10, 2), dtype=np.float64)
    tica_mean = np.zeros(10, dtype=np.float64)
    np.savez(
        path,
        sequence=sequence,
        positions=positions,
        velocities=velocities,
        tica_projection=tica_projection,
        tica_mean=tica_mean,
        tica_dim=2,
    )


def _create_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    for length in (4, 8):
        length_dir = root / "trajectories_subsampled" / "test" / f"{length}AA"
        length_dir.mkdir(parents=True)
        _write_dummy_npz(length_dir / f"SEQ{length}_subsampled.npz", f"SEQ{length}", length)
    return root


@pytest.fixture
def dataset_root(tmp_path: Path) -> Path:
    return _create_dataset(tmp_path)


def test_dataset_lists_records(dataset_root: Path) -> None:
    dataset = ManyPeptidesDataset(root=dataset_root, split="test")
    records = dataset.records
    assert len(records) == 2
    assert {record.sequence for record in records} == {"SEQ4", "SEQ8"}


def test_dataset_filters_by_length(dataset_root: Path) -> None:
    dataset = ManyPeptidesDataset(root=dataset_root, split="test", lengths=[4])
    records = dataset.records
    assert len(records) == 1
    assert records[0].length == 4


def test_dataset_loads_sample(dataset_root: Path) -> None:
    dataset = ManyPeptidesDataset(root=dataset_root, split="test")
    record = dataset.records[0]
    sample = dataset.load(record)
    assert sample.sequence == record.sequence
    assert sample.positions.shape[1] == record.length * 10
    assert sample.tica_projection.shape[1] == sample.tica_dim
    assert sample.source_path == record.path
    assert sample.split == "test"
    assert sample.metadata["source_path"] == record.path
    assert sample.metadata["split"] == "test"


def test_prepare_cache_directory_creates_directory(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    result = prepare_cache_directory(cache_dir)
    assert result == cache_dir
    assert cache_dir.exists()


def test_dataset_raises_when_missing_root(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ManyPeptidesDataset(root=tmp_path / "missing", split="test")
