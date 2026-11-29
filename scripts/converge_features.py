#!/usr/bin/env python3
"""Budget extension, concrete freeze, and first reserved-C evaluation."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('budget', 'freeze', 'evaluate'))
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--training', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.stage == 'budget':
        from jungle_nnue.convergence_training import run
        if args.output is None:
            parser.error('budget requires --output')
        run(ROOT, args.protocol or ROOT / 'configs/experiments/feature-convergence-budget-v1.json', args.dataset, args.output)
    else:
        from jungle_nnue.convergence_evaluation import freeze, evaluate, verify_sources
        if args.training is None or args.protocol is None:
            parser.error('freeze/evaluate require --training and --protocol')
        if args.stage == 'freeze':
            freeze(ROOT, args.dataset, args.training, args.protocol)
        elif args.check_only:
            verify_sources(ROOT, args.dataset, args.training, args.protocol)
            print('Frozen inventory verified; C file was not opened.')
        else:
            if args.output is None:
                parser.error('evaluate requires --output')
            evaluate(ROOT, args.dataset, args.training, args.protocol, args.output)
