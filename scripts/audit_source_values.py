#!/usr/bin/env python3
"""Collect the frozen development-only source value diagnostic."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    from jungle_nnue.data.source_values import run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT/"configs/experiments/source-values-v1.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(ROOT, args.protocol, args.output)
    print("matched", result["rows"], "rows; group W-L MSE:",
          {k: round(v["group_mse"], 6) for k,v in result["metrics"].items()})
