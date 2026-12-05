"""Run one committed, offline den-extension experiment phase."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from jungle_nnue.engine.den_extension_experiment import run
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('probe', 'matches', 'verify'), required=True)
    p.add_argument('--config', default='configs/experiments/den-extension-v2.json')
    args = p.parse_args(); result = run(ROOT, ROOT/args.config, args.phase)
    print(json.dumps({k:result[k] for k in ('complete', 'seconds', 'summary') if k in result}, ensure_ascii=False))
