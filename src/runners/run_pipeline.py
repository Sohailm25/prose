from __future__ import annotations

import hydra
from omegaconf import DictConfig

from . import eval_metrics, run_ais


def run(cfg: DictConfig) -> None:
    """Execute the AIS run followed by evaluation in a single command."""
    run_ais.run(cfg)
    eval_metrics.run(cfg)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
