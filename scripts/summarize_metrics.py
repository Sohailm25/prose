"""Summarize metrics.json into a human-friendly table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, nargs="?", default=Path("logs/metrics.json"))
    parser.add_argument("--top", type=int, default=None, help="Limit the number of sequences shown")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = json.loads(args.metrics.read_text())
    rows = data.get("metrics", [])
    if args.top is not None:
        rows = rows[: args.top]

    if not rows:
        print("No metrics found.")
        return

    headers = ["sequence", "ess", "energy_w2", "tica_w2", "torsion_w2"]
    print("\t".join(headers))
    for row in rows:
        values = [row.get(header, "-") for header in headers]
        formatted = [f"{v:.6g}" if isinstance(v, (int, float)) else str(v) for v in values]
        print("\t".join(formatted))


if __name__ == "__main__":
    main()
