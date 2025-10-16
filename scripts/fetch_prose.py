"""Fetch PROSE model weights from the official release."""

from __future__ import annotations

import argparse
from pathlib import Path

import rich
from huggingface_hub import hf_hub_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default="transferable-samplers/model-weights",
        help="Hugging Face repository containing the PROSE weights.",
    )
    parser.add_argument(
        "--filename",
        default="transferable/prose_up_to_8aa.pth",
        help="Filename of the checkpoint to download.",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("weights"),
        help="Directory to place the downloaded weights.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".hf-cache"),
        help="Local cache directory used by huggingface_hub.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    weight_path = hf_hub_download(
        repo_id=args.repo_id,
        filename=args.filename,
        cache_dir=args.cache_dir,
        local_dir=args.target,
        local_dir_use_symlinks=False,
    )
    rich.print(f"[green]Weights downloaded to {weight_path}[/green]")


if __name__ == "__main__":
    main()
