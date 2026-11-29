#!/usr/bin/env python3
"""Run the committed Jungle feature/architecture adaptation comparison."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jungle_nnue.pikafish_training import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/experiments/pikafish-adaptation-v1.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        run_experiment(args.dataset, args.protocol, args.output, ROOT, args.resume)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Pikafish adaptation failed: {error}\n")


if __name__ == "__main__":
    main()
