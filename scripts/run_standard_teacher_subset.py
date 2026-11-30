"""Execute the separately committed metadata subset after original cost stop."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.data.standard_teacher_subset import analyze, run, verify

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('run','analyze','verify'))
    p.add_argument('--protocol',type=Path,default=Path('configs/experiments/standard-teacher-subset-v2.json'))
    p.add_argument('--output',type=Path,default=Path('artifacts/runs/standard-teacher/v2/verification.json'))
    args=p.parse_args(); root=Path(__file__).resolve().parents[1]
    result=verify(root,args.protocol,args.output) if args.mode=='verify' else {'run':run,'analyze':analyze}[args.mode](root,args.protocol)
    print({k:v for k,v in result.items() if k in ('status_counts','elapsed_seconds','distribution','stability_summary','contrast_summary','selected_states','labels64','teacher_history_turns','pv_halfmoves','max_label_math_error')},flush=True)
