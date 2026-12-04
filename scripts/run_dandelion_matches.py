"""Run/resume frozen models against Dandelion without retraining."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.dandelion_matches import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', default='configs/experiments/dandelion-matches-v1.json')
    args = parser.parse_args()
    result = run(Path(__file__).resolve().parents[1], args.protocol)
    print(result['summary'])
    raise SystemExit(0 if result['complete'] else 2)
