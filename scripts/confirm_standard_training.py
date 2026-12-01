"""Run or recompute the committed one-time standard confirmation protocol."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.standard_confirmation import run, verify

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action', choices=['run','verify'])
    p.add_argument('--protocol',type=Path,default=Path('configs/experiments/standard-confirmation-v1.json'))
    args=p.parse_args(); root=Path(__file__).resolve().parents[1]
    args.protocol=args.protocol.resolve()
    if args.action=='run':
        r=run(root,args.protocol); print(json.dumps({k:r[k] for k in ['rows','components','informative_decisions','summary','teacher_seconds','elapsed_seconds']},ensure_ascii=False))
    else:
        cfg=json.loads(args.protocol.read_text()); print(json.dumps(verify(root,args.protocol,root/cfg['output']/'verification.json')))
