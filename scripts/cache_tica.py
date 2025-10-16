"""Generate or refresh cached TICA projections for evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import rich


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to the raw trajectory frames.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/tica"),
        help="Directory to store computed TICA projections.",
    )
    parser.add_argument(
        "--lag-time",
        type=float,
        default=5.0,
        help="Lag time in picoseconds matching dataset card defaults.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rich.print(
        "[yellow]TICA caching is not yet implemented; this script serves as a placeholder pending metric integration.[/yellow]"
    )


if __name__ == "__main__":
    main()
