#!/usr/bin/env python3
"""Run bounded CPU F1/F2 training on a prepared train/dev observation dataset."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from jungle_nnue.training import run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/training/f1-development-v1.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run_training(args.dataset, args.config, args.output, PROJECT_ROOT)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"training failed: {error}\n")
    print(json.dumps({"final_metrics": report["final_metrics"],
                      "verification": report["verification"]}, ensure_ascii=False, indent=2))
    print(args.output / "result.json")


if __name__ == "__main__":
    main()
