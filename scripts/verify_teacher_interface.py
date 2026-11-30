"""Verify saved teacher transport; no GPU or training."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.engine.teacher_verification import recover_validation, verify

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--recover-protocol',type=Path)
    a=p.parse_args()
    if a.recover_protocol:recover_validation(Path.cwd(),a.recover_protocol,a.folder)
    print(verify(Path.cwd(),a.folder,a.output))
