"""Six additional 32-visit requests; analyze/verify saved responses without rerun."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.data.standard_teacher_stability import analyze_verify, run

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=('run','verify'))
    p.add_argument('--protocol',type=Path,default=Path('configs/experiments/standard-teacher-stability-v3.json'))
    args=p.parse_args(); root=Path(__file__).resolve().parents[1]
    result={'run':run,'verify':analyze_verify}[args.mode](root,args.protocol)
    print({k:v for k,v in result.items() if k in ('elapsed_seconds','status_counts','pairs','teacher_history_turns','pv_halfmoves','max_independent_math_error')},flush=True)
