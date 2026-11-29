#!/usr/bin/env python3
"""Run the committed Small/Medium hard-label comparison and input controls."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from jungle_nnue.supervision_training import run

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=ROOT/'configs/experiments/data-supervision-hard-v1.json')
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=run(ROOT,args.protocol,args.dataset,args.output)
    print(result['summaries'])
