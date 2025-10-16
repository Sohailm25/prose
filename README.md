# PROSE Adaptive Sampling Experiments

This repository houses our engineering-focused exploration of adaptive annealed importance sampling (AIS) and related improvements on top of the PROSE transferable normalizing flow for peptide ensembles.

## Project Scope

- Reproduce PROSE baseline evaluations on the ManyPeptidesMD dataset.
- Engineer principled AIS/SMC schedule search, including CESS-adaptive and learned parametric schedules.
- Integrate logging (stdout + file + Weights & Biases) with full provenance of β schedules, seeds, and metrics.
- Extend the workflow toward phase-two directions (temperature conditioning, internal-coordinate flows, cross-force-field transfer) once the core AIS study lands.

## Repository Layout

- `docs/`: reference papers, background research, and finalized PRD.
- `configs/`: Hydra configuration hierarchy for experiments, data, evaluation, and logging.
- `src/`: implementation modules for data loading, models, energy evaluation, sampling algorithms, metrics, runners, and utilities.
- `tests/`: unit, integration, and end-to-end suites executed under a strict TDD workflow.
- `scripts/`: automation for dataset download, cache preparation, and orchestration.
- `journal/`: running lab notes capturing assumptions, decisions, and open questions.
- `reports/`: assets for paper-generation (figures, tables, manuscript sources).

## Getting Started

Full setup instructions, environment details, and run commands will live in the forthcoming `CONTRIBUTING.md` once the infrastructure is in place.

### Local Workflow

1. **Install tooling**
   ```bash
   python -m pip install -r requirements.txt
   ```
   Optional: add `torch`, `openmm`, `pot`, and `cma` if you plan to execute the full AIS pipeline locally (unit tests expect them when present).

2. **Fetch assets**
   ```bash
   python scripts/download_data.py --target data/raw
   python scripts/fetch_prose.py --target weights
   ```
   The weight archive currently publishes the transferable PROSE state dict (`transferable/prose_up_to_8aa.pth`). Loading it requires the upstream module definition; point `configs/model/builder.yaml` at your builder function if you want to use the pretrained flow.

3. **Develop & test**
   ```bash
   PYTHONPATH=. python -m pytest tests/unit
   PYTHONPATH=. python -m pytest tests/integration
   ```

4. **Run the replay baseline (no GPU needed)**
   ```bash
   make run-ais  # writes logs/<sequence>/ artefacts, including particles and weights
   make eval-metrics logging.log_dir=logs  # computes energy/TICA/torsion W2 metrics
   ```
   or execute both steps in one shot with `make run-pipeline`.

5. **Switching proposals**
   - Replay: `model.kind=replay`
   - TorchScript: point to your scripted module, e.g. `model=torchscript model.checkpoint=/path/to/module.pt`
   - Builder: `model=builder model.builder=package.module:create_proposal`

   The torch wrapper expects callable `sample()` / `log_prob()` methods that accept the peptide sequence; see `configs/model/torchscript.yaml` for the default kwargs.

6. **Energy backend**
   By default, the pipeline uses the OpenMM evaluator (`configs/energy/openmm.yaml`) which extracts cached PDBs from the dataset tarballs. Swap `energy.kind` to `dummy` if you want to bypass OpenMM during smoke tests.

7. **GPU + PROSE runs**
   - Install the optional dependencies: `python -m pip install torch openmm pot cma`.
   - Make sure the PROSE architecture is importable (e.g., by adding the official repo to `PYTHONPATH` or scripting the released module) and override the model config:
     ```bash
     make run-pipeline model=builder model.builder=transferable_samplers.prose:create_proposal device=cuda experiments.max_systems=30 data.lengths=[4]
     ```
   - Summarize the results with `python scripts/summarize_metrics.py logs/metrics.json` to produce a compact table for reporting.

### Dataset Snapshot

```
# download only the evaluation-ready subsampled splits
python scripts/download_data.py \
  --dataset transferable-samplers/many-peptides-md \
  --target data/raw

export PROSE_DATA_ROOT="$PWD/data/raw"
```

### Metrics

`src/runners.eval_metrics` now reports:

- `energy_w2`: 1D Wasserstein-2 distance between AIS and reference energies (weights honoured).
- `tica_w2`: Wasserstein-2 distance in the learned TICA subspace (lag configurable via `eval.tics.lag_steps`).
- `torsion_w2`: Wasserstein-2 distance of backbone φ/ψ angles computed from the cached PDB topology.

Missing dependencies (e.g. `pot`, `openmm`) gracefully disable the relevant metric.
