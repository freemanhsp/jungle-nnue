"""Run the predeclared, frozen-weight handcrafted-loss diagnostic."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jungle_nnue.engine.hand_loss_probe import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/hand-loss-probe-v1.json')
    args = parser.parse_args()
    result = run(ROOT, ROOT / args.config)
    print(json.dumps({k: result[k] for k in ('complete', 'seconds')}, ensure_ascii=False))
