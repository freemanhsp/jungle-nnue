"""Audit saved complete-depth diagnostic evidence without rerunning games."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.engine.decision_verification import verify

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=Path('artifacts/runs/fixed-depth-decisions/v1'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    print(json.dumps(verify(root, root / args.run, root / args.output), ensure_ascii=False))
