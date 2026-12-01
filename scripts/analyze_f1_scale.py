"""Export saved curves and prespecified paired confirmation effects, no new inference."""
import csv
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.supervision_study import committed_config
from jungle_nnue.engine.teacher import write_json
root=Path(__file__).resolve().parents[1];base=root/'artifacts/runs/f1-data-scale/v1'
protocol=root/'docs/experiments/f1-data-scale/analysis-protocol.json';cfg=committed_config(root,protocol)
train=json.loads((base/'training/result.json').read_text());confirm=json.loads((base/'confirmation/result.json').read_text())
for folder in ['training','confirmation']:
 if json.loads((base/folder/'verification.json').read_text())['result_sha256']!=sha256_file(base/folder/'result.json'):
  raise ValueError('unverified result: '+folder)
output=base/'analysis';output.mkdir(exist_ok=False)
summary={}
for level in ['A','B','C']:
 trials=[r for r in train['trials'] if r['level']==level];cs=[r for r in confirm['trials'] if r['condition']=='scale-'+level]
 summary[level]={'rows':trials[0]['train_rows'],'selected_epochs':[r['selected_epoch'] for r in trials]}
 for split in ['train','dev']:
  summary[level][split]={k:float(np.mean([r[split]['metrics'][k] for r in trials])) for k in ['teacher_kl','utility_mse']}
 summary[level]['confirmation']={k:float(np.mean([r['metrics'][k] for r in cs])) for k in ['teacher_kl','utility_mse']}
 summary[level]['same_inventory']={k:float(np.mean([r['same_inventory_decisions'][k] for r in cs])) for k in ['teacher_utility_regret','top_choice_accuracy'] if all(k in r['same_inventory_decisions'] for r in cs)}
effects=[]
for first,second in cfg['pairs']:
 for metric in cfg['metrics']:
  section='metrics' if metric=='teacher_kl' else 'same_inventory_decisions';name='teacher_kl' if metric=='teacher_kl' else 'teacher_utility_regret'
  left=[r[section]['per_component'] for r in confirm['trials'] if r['condition']==first]
  right=[r[section]['per_component'] for r in confirm['trials'] if r['condition']==second]
  groups=sorted(set.intersection(*(set(v) for v in left+right)))
  differences=[float(np.mean([v[g][name] for v in left])-np.mean([v[g][name] for v in right])) for g in groups]
  if differences:
   rng=np.random.default_rng(cfg['seed']);arr=np.asarray(differences)
   samples=np.sort(arr[rng.integers(0,len(arr),size=(cfg['bootstrap_samples'],len(arr)))].mean(1))
   interval=[float(samples[math.floor((len(samples)-1)*q)]) for q in cfg['family_percentiles']];mean=float(arr.mean())
  else:interval=None;mean=None
  effects.append({'first':first,'second':second,'metric':name,'components':len(groups),'mean_difference':mean,
    'family_interval':interval,'per_component':dict(zip(groups,differences)),'supports_lower_error':bool(interval and interval[1]<0)})
curves=[]
for trial in train['trials']:
 folder=(root/trial['path']).parent
 for e in json.loads((folder/'curve.json').read_text()):
  curves.append({'level':trial['level'],'seed':trial['seed'],'rows':trial['train_rows'],'epoch':e['epoch'],
   'optimizer_steps':e['step'],'samples_seen':e['samples_seen'],'train_kl':e['metrics']['train']['teacher_kl'],
   'dev_kl':e['metrics']['dev']['teacher_kl'],'selected':int(e['epoch']==trial['selected_epoch'])})
with (output/'learning-curves.csv').open('w',newline='') as stream:
 writer=csv.DictWriter(stream,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
result={'record_date':'2026-12-02','summary':summary,'effects':effects,
 'training_result_sha256':sha256_file(base/'training/result.json'),'confirmation_result_sha256':sha256_file(base/'confirmation/result.json'),
 'analysis_protocol_sha256':sha256_file(protocol),'learning_curves_sha256':sha256_file(output/'learning-curves.csv'),
 'selection_after_confirmation':False,'new_training':False,'teacher_calls':0}
write_json(output/'result.json',result);print(json.dumps(summary,ensure_ascii=False))
