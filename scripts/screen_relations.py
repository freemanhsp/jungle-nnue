#!/usr/bin/env python3
"""Run fixed small/full feature screening without evaluating reserved test."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jungle_nnue.screening import run_screening

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/experiments/shared-relations-screening-v1.json")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        run_screening(args.dataset, args.protocol, args.output, ROOT)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"screening failed: {error}\n")
    print(args.output / "result.json")

if __name__ == "__main__":
    main()
