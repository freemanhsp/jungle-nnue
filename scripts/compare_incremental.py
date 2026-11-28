#!/usr/bin/env python3
"""Compare fixed full/delta and single/dual inference on consecutive train/dev observations."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from jungle_nnue.incremental_comparison import load_protocol, run_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--screening", required=True, type=Path)
    parser.add_argument("--protocol", type=Path, default=ROOT/"configs/experiments/incremental-comparison-v1.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.check_only:
            _, _, info = load_protocol(args.dataset, args.screening, args.protocol, ROOT)
            print(info["transitions"], "verified train/dev transitions; test not opened; models not executed")
        else:
            if args.output is None:
                parser.error("--output is required for comparison")
            run_comparison(args.dataset, args.screening, args.protocol, args.output, ROOT)
            print(args.output/"result.json")
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"incremental comparison failed: {error}\n")


if __name__ == "__main__":
    main()
