"""Thin commands for the staged fixed-F1 scale experiment."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','labels','prepare','train','verify_training','confirmation','verify_confirmation','probe','matches','verify_matches'])
p.add_argument('--protocol',type=Path,required=True);args=p.parse_args();root=Path(__file__).resolve().parents[1]
if args.action in ('generate','labels','prepare'):
 from jungle_nnue.data import scale_dataset
 function=getattr(scale_dataset,args.action)
elif args.action in ('train','verify_training'):
 from jungle_nnue import scale_training
 function=scale_training.run if args.action=='train' else scale_training.verify
else:
 from jungle_nnue import transfer_evaluation
 function=getattr(transfer_evaluation,args.action)
r=function(root,args.protocol.resolve())
print(json.dumps({'action':args.action,'complete':True,'seconds':r.get('elapsed_seconds',r.get('seconds'))},ensure_ascii=False),flush=True)
