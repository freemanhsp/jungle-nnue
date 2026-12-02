"""Thin entry for the frozen diagnosis/selection batch."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

p=argparse.ArgumentParser()
p.add_argument('action',choices=['diagnose','stability','train','verify_training','prepare_pairs','rank_train','verify_rank','leaves'])
p.add_argument('--protocol',type=Path,required=True)
a=p.parse_args(); root=Path(__file__).resolve().parents[1]
if a.action in ('diagnose','stability'):
    from jungle_nnue import decision_diagnosis
    function=decision_diagnosis.run if a.action=='diagnose' else decision_diagnosis.stability
elif a.action in ('train','verify_training'):
    from jungle_nnue import decision_selection
    function=decision_selection.run if a.action=='train' else decision_selection.verify
elif a.action=='leaves':
    from jungle_nnue.decision_leaf_audit import run as function
else:
    from jungle_nnue import decision_rank_training
    function={'prepare_pairs':decision_rank_training.prepare_pairs,'rank_train':decision_rank_training.run,'verify_rank':decision_rank_training.verify}[a.action]
r=function(root,a.protocol.resolve())
print(json.dumps({'action':a.action,'complete':True,'seconds':r.get('elapsed_seconds'),'gate':r.get('gate')},ensure_ascii=False),flush=True)
