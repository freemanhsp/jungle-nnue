"""Bind the one permitted conditional ranking pilot; never overwrite protocols."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.transfer_plan import bound,create

p=argparse.ArgumentParser();p.add_argument('action',choices=['stability','pairs','training']);a=p.parse_args()
root=Path(__file__).resolve().parents[1];base=root/'artifacts/runs/decision-selection/v1'
diag=root/'configs/experiments/decision-selection-diagnosis-retry3.json'
if a.action=='stability':
    cfg=json.loads(diag.read_text());cfg['inputs']['diagnosis']=bound(root,base/'diagnosis-retry3/result.json')
    cfg.update(output='artifacts/runs/decision-selection/v1/teacher-stability',teacher_seconds=120)
    create(root/'configs/experiments/decision-selection-stability-v1.json',cfg)
else:
    cfg=json.loads((root/'configs/experiments/decision-selection-training-v1.json').read_text())
    cfg['inputs'].update({
        'diagnosis':bound(root,base/'diagnosis-retry3/result.json'),
        'stability':bound(root,base/'teacher-stability/result.json'),
        'package':bound(root,'artifacts/runs/f1-data-scale/v1/dataset/expanded-package.json'),
        'teacher_protocol':bound(root,'configs/experiments/teacher-v2-v1.json'),
        'baseline':bound(root,base/'training/result.json')})
    if not json.loads((base/'teacher-stability/result.json').read_text())['passed']:
        raise ValueError('teacher ranking supplement failed; do not train')
    if a.action=='pairs':
        cfg.update(schema='jungle-conditional-ranking-pairs-v1',output='artifacts/runs/decision-selection/v1/train-pair-stability',
                   pairs_per_profile=8,minimum_stable_pairs=16,teacher_seconds=300)
        create(root/'configs/experiments/decision-selection-pairs-v1.json',cfg)
    else:
        cfg['inputs']['stable_pairs']=bound(root,base/'train-pair-stability/result.json')
        if not json.loads((base/'train-pair-stability/result.json').read_text())['passed']:
            raise ValueError('TRAIN pair support insufficient; do not train')
        cfg.update(schema='jungle-conditional-ranking-training-v1',output='artifacts/runs/decision-selection/v1/rank-training',
                   rank_weight=.1,rank_temperature=.1)
        create(root/'configs/experiments/decision-selection-rank-training-v1.json',cfg)
