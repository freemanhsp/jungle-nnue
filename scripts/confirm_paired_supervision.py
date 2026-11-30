#!/usr/bin/env python3
"""Freeze all models or run the first independently held-out E evaluation."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from jungle_nnue.paired_evaluation import freeze,evaluate
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['freeze','evaluate'])
    p.add_argument('--protocol',type=Path,default=ROOT/'configs/experiments/paired-confirmation-v1.json')
    p.add_argument('--freeze',type=Path,default=ROOT/'docs/experiments/supervision-feature-study/frozen-models.json')
    a=p.parse_args()
    if a.action=='freeze': r=freeze(ROOT,a.protocol); print('frozen models',len(r['models']),r['D_selected_nnue_condition'])
    else: r=evaluate(ROOT,a.protocol,a.freeze); print(r['primary_effects'])
