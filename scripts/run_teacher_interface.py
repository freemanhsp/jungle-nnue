"""Offline build/inspection/GPU pilot; no training and no data download."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.engine.teacher import prepare, run

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('prepare','inspect','gpu'))
    parser.add_argument('--protocol',type=Path,default=Path('configs/experiments/teacher-interface-v1.json'))
    parser.add_argument('--name',default='inspect-v1')
    parser.add_argument('--case-limit',type=int)
    parser.add_argument('--visits',type=int,default=8)
    args=parser.parse_args(); root=Path(__file__).resolve().parents[1]
    if args.mode=='prepare': prepare(root,args.protocol)
    else: run(root,args.protocol,args.name,args.mode=='gpu',args.case_limit,args.visits)
