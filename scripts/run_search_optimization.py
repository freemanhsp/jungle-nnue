"""Run one frozen search probe, match batch or saved-record verification phase."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from jungle_nnue.engine.search_experiment import run
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('probe','matches','verify'),required=True)
    parser.add_argument('--config',default='configs/experiments/search-optimization-v1.json')
    args=parser.parse_args()
    value=run(ROOT,ROOT/args.config,args.phase)
    print(json.dumps({k:value[k] for k in ('complete','seconds','summary') if k in value},ensure_ascii=False))
