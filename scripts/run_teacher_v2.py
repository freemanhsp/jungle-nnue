"""Offline versioned teacher build/inspection/pilot; never trains weights."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.engine.teacher_v2 import build
from jungle_nnue.data.teacher_v2_pilot import run

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('build','inspect','pilot'))
    parser.add_argument('--protocol',type=Path,default=Path('configs/experiments/teacher-v2-v1.json'))
    args=parser.parse_args(); root=Path(__file__).resolve().parents[1]
    result=build(root,args.protocol) if args.mode=='build' else run(root,args.protocol,args.mode=='pilot')
    print({k:v for k,v in result.items() if k in ('seconds','elapsed_seconds','independent_audits','root_max_seconds','recommend_max_seconds','comparisons')},flush=True)
