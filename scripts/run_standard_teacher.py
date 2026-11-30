"""Bounded local branch/teacher feasibility package, without training."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.data.standard_teacher import analyze, generate, main_batch, pilot

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('generate','pilot','main','analyze'))
    parser.add_argument('--protocol',type=Path,default=Path('configs/experiments/standard-teacher-v1.json'))
    args=parser.parse_args(); root=Path(__file__).resolve().parents[1]
    result={'generate':generate,'pilot':pilot,'main':main_batch,'analyze':analyze}[args.mode](root,args.protocol)
    print({k:v for k,v in result.items() if k in ('elapsed_seconds','status_counts','proceed','forecast_seconds','remaining_requests','stability_summary','contrast_summary','distribution','coverage')},flush=True)
