"""Run the committed CUDA 10k/100k comparison."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.large_data_training import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default='configs/experiments/large-data-training-v1.json')
    args = parser.parse_args()
    result = run(Path(__file__).resolve().parents[1], args.protocol)
    print({k: result[k] for k in ('new_trials', 'historical_trials', 'elapsed_seconds', 'artifact_bytes')})
