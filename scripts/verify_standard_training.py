"""Audit completed training artifacts without optimization or confirmation reads."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.standard_training_verification import verify

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--protocol', type=Path, default=Path('configs/experiments/standard-training-proposal-v1.json'))
    p.add_argument('--output', type=Path, default=Path('artifacts/runs/standard-training/v1/verification.json'))
    args = p.parse_args()
    r = verify(Path(__file__).resolve().parents[1], args.protocol, args.output)
    print(json.dumps({k: r[k] for k in ('trials', 'maximum_forward_error', 'maximum_curve_metric_error', 'verification_seconds')}))
