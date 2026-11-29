#!/usr/bin/env python3
"""Run committed branch-scale / early-checkpoint diagnostics on train/dev."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jungle_nnue.signal_training import run_experiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/experiments/pikafish-signal-v1.json")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run_experiment(args.dataset, args.protocol, args.output, ROOT)
