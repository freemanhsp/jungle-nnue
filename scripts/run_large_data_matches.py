"""Run the frozen common-depth comparison for the enlarged dataset."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.large_data_matches import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default='configs/experiments/large-data-matches-v1.json')
    args = parser.parse_args()
    result = run(Path(__file__).resolve().parents[1], args.protocol)
    print({k: result[k] for k in ('complete', 'expected_games', 'elapsed_seconds', 'charged_nodes')})
    raise SystemExit(0 if result['complete'] else 2)
