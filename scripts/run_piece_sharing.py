#!/usr/bin/env python3
"""Run the committed 30-trial material/position study, reading only Small/Medium/D."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jungle_nnue.piece_sharing_study import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'configs/experiments/piece-sharing-v1.json')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(ROOT, args.protocol, args.dataset, args.output)
