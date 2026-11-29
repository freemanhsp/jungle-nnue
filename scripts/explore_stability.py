#!/usr/bin/env python3
"""Run the committed 60-trial Pikafish stability exploration, on train/dev only."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jungle_nnue.stability_training import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts/runs/pikafish-adaptation/v1")
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/experiments/pikafish-stability-v1.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        run_experiment(args.dataset, args.source, args.protocol, args.output, ROOT, args.resume)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"stability exploration failed: {error}\n")


if __name__ == "__main__":
    main()
