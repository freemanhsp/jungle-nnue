"""Probe, run or independently verify committed experiment-0028 games."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.leaf_transfer_matches import probe, run, verify

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['probe', 'run', 'verify'])
    parser.add_argument('--protocol', type=Path, required=True)
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = {'probe': probe, 'run': run, 'verify': verify}[arguments.action](root, arguments.protocol)
    print(json.dumps({k: v for k, v in result.items() if k not in ('games', 'code_sha256')}, ensure_ascii=False))
    if result.get('passed') is False or result.get('complete') is False:
        sys.exit(2)
