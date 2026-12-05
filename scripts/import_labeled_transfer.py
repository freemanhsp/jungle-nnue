#!/usr/bin/env python3
"""Import a frozen cross-device label export without modifying its sources."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.labeled_transfer import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = run(root, args.protocol)
    print(json.dumps({k: v for k, v in result.items() if k != 'manifest'}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
