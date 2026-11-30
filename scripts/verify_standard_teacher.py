"""Verify saved package/transport/labels with independent complete-turn rules."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.data.standard_teacher_verification import verify

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol',type=Path,default=Path('configs/experiments/standard-teacher-v1.json'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/runs/standard-teacher/v1/verification.json'))
    args=parser.parse_args()
    print(verify(Path(__file__).resolve().parents[1],args.protocol,args.output),flush=True)
