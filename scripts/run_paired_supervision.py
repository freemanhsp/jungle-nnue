#!/usr/bin/env python3
"""Run the bound fixed paired NNUE/CNN matrix without E."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from jungle_nnue.paired_training import run
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=ROOT/'configs/experiments/paired-supervision-v1.json')
    args=p.parse_args(); run(ROOT,args.protocol)
