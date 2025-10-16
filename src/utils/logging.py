from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional


@dataclass(frozen=True)
class WandbSettings:
    enabled: bool
    entity: Optional[str]
    project: str
    group: Optional[str]
    job_type: Optional[str]
    mode: str
    log_artifacts: bool
    tags: Iterable[str]


def _ensure_stream_handler(logger: logging.Logger, level: int) -> None:
    for handler in logger.handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            handler.setLevel(level)
            return
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)


def _ensure_file_handler(logger: logging.Logger, log_file: Path, level: int) -> None:
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename) == log_file:
            handler.setLevel(level)
            return
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


def configure_logging(name: str, level: int = logging.INFO, log_file: Optional[Path] = None) -> logging.Logger:
    """Configure and return a module-level logger with optional file handler."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    _ensure_stream_handler(logger, level)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        _ensure_file_handler(logger, Path(log_file), level)

    return logger


def setup_wandb(settings: WandbSettings, config: Optional[dict[str, Any]] = None) -> Optional[Any]:
    """Initialize a Weights & Biases run given structured settings."""
    if not settings.enabled:
        return None

    try:
        import wandb
    except ImportError as exc:  # pragma: no cover - depends on optional dependency
        raise RuntimeError("wandb must be installed to enable logging") from exc

    run = wandb.init(
        entity=settings.entity,
        project=settings.project,
        group=settings.group,
        job_type=settings.job_type,
        mode=settings.mode,
        config=config or {},
        settings=wandb.Settings(start_method="thread"),
        tags=list(settings.tags),
    )

    if settings.log_artifacts and run is not None:
        run.config.update({"log_artifacts": True})
    return run


def teardown_wandb(run: Optional[Any]) -> None:
    """Safely finish a Weights & Biases run if provided."""
    if run is None:
        return
    try:
        import wandb
    except ImportError:  # pragma: no cover - defensive
        return
    wandb.finish()
