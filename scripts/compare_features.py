#!/usr/bin/env python3
"""Run the fixed F1/F2/capacity development comparison."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from jungle_nnue.comparison import run_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "configs/experiments/f2-development-v1.json")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        run_comparison(args.dataset, args.protocol, args.output, PROJECT_ROOT)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"comparison failed: {error}\n")
    print(args.output / "result.json")


if __name__ == "__main__":
    main()
