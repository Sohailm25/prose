from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

import hydra
from omegaconf import DictConfig, OmegaConf

from src.data.loader_manypeptides import ManyPeptidesDataset
from src.energy.evaluator import build_energy_evaluator
from src.models import build_proposal
from src.sampling import BetaSchedule, build_adaptive_schedule, geometric_beta_schedule, run_ais as run_ais_sampling
from src.utils.logging import WandbSettings, configure_logging, setup_wandb, teardown_wandb
from src.utils.seeding import seed_everything


def _extract_wandb_settings(cfg: DictConfig) -> WandbSettings:
    tags = cfg.logging.get("tags", [])
    return WandbSettings(
        enabled=bool(cfg.logging.enabled),
        entity=cfg.logging.entity,
        project=cfg.logging.project,
        group=cfg.logging.group,
        job_type=cfg.logging.job_type,
        mode=cfg.logging.mode,
        log_artifacts=bool(cfg.logging.log_artifacts),
        tags=tuple(tags),
    )


def _build_schedule(schedule_cfg: DictConfig, energies: np.ndarray, adaptive_cfg: DictConfig) -> BetaSchedule | np.ndarray:
    kind = schedule_cfg.get("kind", "geometric")
    if kind == "geometric":
        stages = int(schedule_cfg.get("stages", 32))
        gamma = float(schedule_cfg.get("gamma", 1.0))
        return geometric_beta_schedule(stages=stages, gamma=gamma)
    if kind == "adaptive":
        target = float(adaptive_cfg.get("target_cess", 0.7))
        max_stages = int(adaptive_cfg.get("max_stages", 64))

        def delta(beta_prev: float, beta_next: float) -> np.ndarray:
            return -(beta_next - beta_prev) * energies

        return build_adaptive_schedule(
            delta_log_weight_fn=delta,
            target_cess=target,
            max_stages=max_stages,
        )
    raise ValueError(f"unknown schedule kind: {kind}")


def _summarise_results(sequence: str, energies: np.ndarray, ais_result: Any) -> dict[str, Any]:
    return {
        "sequence": sequence,
        "num_particles": int(energies.shape[0]),
        "final_ess": float(ais_result.final_ess),
        "final_ess_clipped": float(ais_result.final_ess_clipped),
        "schedule": ais_result.betas.tolist(),
    }


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _serialise_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    serialisable: dict[str, Any] = {}
    for key, value in metadata.items():
        if isinstance(value, np.ndarray):
            serialisable[key] = value.tolist()
        elif isinstance(value, (np.floating, np.integer)):
            serialisable[key] = value.item()
        else:
            serialisable[key] = value
    return serialisable


def run(cfg: DictConfig) -> None:
    seed = int(cfg.seed)
    seed_everything(seed, deterministic=bool(cfg.get("deterministic", True)))

    log_dir = Path(cfg.logging.log_dir)
    _ensure_dir(log_dir)
    log_file = log_dir / "run.log"
    logger = configure_logging("prose", level=logging.INFO, log_file=log_file)
    logger.info("Initialising experiment: %s", cfg.experiments.name)

    dataset = ManyPeptidesDataset(root=cfg.data.root, split=cfg.data.split, lengths=cfg.data.get("lengths"))
    proposal = build_proposal(cfg.model)
    energy_evaluator = build_energy_evaluator(cfg.energy)
    rng = np.random.default_rng(seed)

    max_systems = int(cfg.experiments.get("max_systems", len(dataset)))
    num_samples = int(cfg.experiments.sampler.num_samples)
    clip_fraction = float(cfg.experiments.sampler.get("clip_fraction", 0.0))
    experiment_logging = cfg.experiments.get("logging", {})
    save_particles = bool(
        experiment_logging.get("save_particles", cfg.logging.get("save_particles", False))
    )
    save_metadata = bool(
        experiment_logging.get("save_metadata", cfg.logging.get("save_metadata", True))
    )

    wandb_settings = _extract_wandb_settings(cfg)
    wandb_run: Optional[Any] = None

    results: list[dict[str, Any]] = []
    artifact_paths: list[Path] = []

    try:
        if wandb_settings.enabled:
            wandb_config = OmegaConf.to_container(cfg, resolve=True)
            wandb_run = setup_wandb(settings=wandb_settings, config=wandb_config)

        for idx, record in enumerate(dataset.records[:max_systems]):
            sample = dataset.load(record)
            logger.info("Processing sequence %s (%d/%d)", sample.sequence, idx + 1, max_systems)

            proposal_output = proposal.sample(sample, num_samples=num_samples, rng=rng)
            ais_positions = proposal_output.positions
            energies = energy_evaluator.compute(sample, ais_positions)

            schedule = _build_schedule(cfg.experiments.sampler.schedule, energies, cfg.experiments.sampler.adaptive)
            schedule_array = schedule.betas if isinstance(schedule, BetaSchedule) else schedule

            ais_result = run_ais_sampling(
                energies=energies,
                log_q=proposal_output.log_q,
                schedule=schedule_array,
                com_correction=proposal_output.com_log_density,
                clip_fraction=clip_fraction,
            )

            ess = ais_result.final_ess
            logger.info("Sequence %s | ESS/N %.4f", sample.sequence, ess)

            summary = _summarise_results(sample.sequence, energies, ais_result)
            results.append(summary)

            sequence_dir = log_dir / sample.sequence
            _ensure_dir(sequence_dir)
            state_path = sequence_dir / "ais_state.npz"
            np.savez(
                state_path,
                betas=ais_result.betas,
                log_weights=ais_result.log_weights,
                normalized_weights=ais_result.normalized_weights,
                clipped_weights=ais_result.clipped_weights,
                ess_history=ais_result.ess_history,
                energies=energies,
                log_q=proposal_output.log_q,
                com_log_density=(
                    proposal_output.com_log_density if proposal_output.com_log_density is not None else np.array([])
                ),
                has_com_log_density=proposal_output.com_log_density is not None,
            )
            artifact_paths.append(state_path)
            particle_path: Optional[Path] = None
            if save_particles:
                particle_path = sequence_dir / "positions.npy"
                np.save(particle_path, ais_positions)

            metadata = _serialise_metadata(proposal_output.metadata)
            if metadata and save_metadata:
                (sequence_dir / "proposal_metadata.json").write_text(json.dumps(metadata, indent=2))

            if wandb_run is not None:
                wandb_run.log({
                    "sequence": sample.sequence,
                    "ess": ess,
                    "ess_clipped": ais_result.final_ess_clipped,
                })
                if cfg.logging.log_artifacts and particle_path is not None:
                    artifact_paths.append(particle_path)

        results_path = log_dir / "results.json"
        results_path.write_text(json.dumps({"results": results}, indent=2))

        if wandb_run is not None and cfg.logging.log_artifacts and artifact_paths:
            try:
                import wandb
            except ImportError:
                logger.warning("wandb not installed; skipping artifact upload")
            else:
                artifact = wandb.Artifact(name=f"ais-run-{cfg.experiments.name}", type="ais")
                for path in artifact_paths:
                    if path.exists():
                        artifact.add_file(str(path), name=str(path.relative_to(log_dir)))
                wandb_run.log_artifact(artifact)

    finally:
        teardown_wandb(wandb_run)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
