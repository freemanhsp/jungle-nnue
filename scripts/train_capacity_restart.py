"""Train the frozen capacity and existing relation-model comparison."""
import argparse
from pathlib import Path
from jungle_nnue.capacity_restart_training import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default='configs/experiments/capacity-restart-v1.json')
    args = parser.parse_args()
    result = run(Path.cwd(), Path(args.protocol))
    print('completed', len(result['trials']), 'trials; reused', result['reused_trials'], flush=True)
