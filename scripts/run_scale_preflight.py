"""Offline source audit and actual teacher quality gates."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue import scale_preflight

p=argparse.ArgumentParser(); p.add_argument('action',choices=['source_audit','teacher_check'])
p.add_argument('--protocol',type=Path,default=Path('configs/experiments/f1-scale-preflight-v1.json'))
args=p.parse_args(); root=Path(__file__).resolve().parents[1]
print(getattr(scale_preflight,args.action)(root,args.protocol.resolve()))
