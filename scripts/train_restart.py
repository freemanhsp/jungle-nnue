"""Run the committed F1 restart-data comparison."""
import argparse
from pathlib import Path

from jungle_nnue.restart_training import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default='configs/experiments/f1-restart-v1.json')
    args = parser.parse_args()
    result = run(Path.cwd(), Path(args.protocol))
    print('completed', len(result['trials']), 'trials', round(result['elapsed_seconds'], 2), 'seconds')
