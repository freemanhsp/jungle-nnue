"""Rebuild only the missing report; no GPU or model forward execution."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.standard_confirmation_recovery import recover
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1];r=recover(root,root/'configs/experiments/standard-confirmation-recovery-v3.json')
    print(json.dumps({k:r[k] for k in ['rows','components','informative_decisions','summary','teacher_seconds','recovery']},ensure_ascii=False))
