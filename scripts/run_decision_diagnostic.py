"""Run the committed, bounded complete-depth decision diagnostic."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.engine.decision_diagnostic import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, default=Path('configs/experiments/fixed-depth-decisions-v1.json'))
    args = parser.parse_args()
    root = Path.cwd()
    result = run(root, root / args.protocol)
    print(f"Complete={result['complete']}; {result['complete_tables']}/{result['expected_tables']} tables; "
          f"{result['nodes']} nodes in {result['seconds']:.2f}s")
