#!/usr/bin/env python3
"""Execute the frozen small label-production acceptance check."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.label_production_check import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/label-production-check-v1.json')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = run(root, root / args.config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
