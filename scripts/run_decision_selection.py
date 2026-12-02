"""Thin entry for the frozen diagnosis/selection batch."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

p=argparse.ArgumentParser()
p.add_argument('action',choices=['diagnose','train','verify_training','generate','confirmation','verify_confirmation','matches','verify_matches'])
p.add_argument('--protocol',type=Path,required=True)
a=p.parse_args(); root=Path(__file__).resolve().parents[1]
if a.action=='diagnose':
    from jungle_nnue.decision_diagnosis import run as function
elif a.action in ('train','verify_training'):
    from jungle_nnue import decision_selection
    function=decision_selection.run if a.action=='train' else decision_selection.verify
else:
    from jungle_nnue import decision_evaluation
    function=getattr(decision_evaluation,a.action)
r=function(root,a.protocol.resolve())
print(json.dumps({'action':a.action,'complete':True,'seconds':r.get('elapsed_seconds'),'gate':r.get('gate')},ensure_ascii=False),flush=True)
