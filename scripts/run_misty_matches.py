"""Run one committed offline Misty ladder phase."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from jungle_nnue.engine.misty_match_experiment import run
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=('probe','matches','verify'),required=True)
    p.add_argument('--config',default='configs/experiments/misty-ladder-v1.json')
    p.add_argument('--rustc',default='rustc')
    args=p.parse_args();value=run(ROOT,ROOT/args.config,args.phase,args.rustc)
    print(json.dumps({k:value[k] for k in ('complete','seconds','summary') if k in value},ensure_ascii=False))
