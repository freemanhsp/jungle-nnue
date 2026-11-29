#!/usr/bin/env python3
"""Evaluate the committed new-reserve protocol or check weights without test IO."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jungle_nnue.pikafish_holdout import run_holdout, verify_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/experiments/pikafish-adaptation-holdout-v1.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.check_only:
            verify_sources(args.dataset, args.training, args.protocol, ROOT)
            print("Committed protocol and all 39 frozen weights match; test file not opened.")
        else:
            if args.output is None:
                parser.error("--output is required")
            run_holdout(args.dataset, args.training, args.protocol, args.output, ROOT)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"reserved evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
