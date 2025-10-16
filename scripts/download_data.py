"""Download ManyPeptidesMD dataset assets required for experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import rich
from huggingface_hub import snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="transferable-samplers/many-peptides-md",
        help="Hugging Face dataset repository to download.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional git revision on the dataset repository.",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("data/raw"),
        help="Destination directory for the dataset snapshot.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".hf-cache"),
        help="Local cache directory used by huggingface_hub.",
    )
    parser.add_argument(
        "--allow-patterns",
        nargs="*",
        default=["trajectories_subsampled/**/*"],
        help="Glob patterns of files to download (defaults to subsampled eval data).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_download(
        repo_id=args.dataset,
        revision=args.revision,
        repo_type="dataset",
        cache_dir=args.cache_dir,
        local_dir=args.target,
        allow_patterns=args.allow_patterns,
        local_dir_use_symlinks=False,
    )
    rich.print(f"[green]Dataset downloaded to {snapshot_path}[/green]")


if __name__ == "__main__":
    main()
