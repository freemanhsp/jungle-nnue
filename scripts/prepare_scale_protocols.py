"""Bind staged scale protocols and weights before each real execution."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.transfer_plan import bound,create
from jungle_nnue.data.standard_training_inputs import load
from jungle_nnue.features import FEATURE_SCHEMA

p=argparse.ArgumentParser();p.add_argument('action',choices=['dataset','labels','prepare','training','freeze'])
a=p.parse_args();root=Path(__file__).resolve().parents[1];base=root/'artifacts/runs/f1-data-scale/v1'

if a.action=='dataset':
 quality=json.loads((base/'preflight/teacher-quality.json').read_text())
 if not quality['passed']:raise ValueError('teacher quality failed; stop affected training')
 paths={'quality':base/'preflight/teacher-quality.json','source_audit':base/'preflight/source-audit.json',
 'historical_graph':'artifacts/data/paired-supervision-v1/prepared/graph-anchors.json.gz',
 'pilot_package':'artifacts/runs/standard-teacher/v1/package.json',
 'frozen_f1':'artifacts/runs/rules-search-baseline/exports-v1/f1-h64-soft.json',
 'teacher_protocol':'configs/experiments/teacher-v2-v1.json',
 'old_standard':'artifacts/runs/standard-dataset/v1/expanded-package.json',
 'old_transfer':'artifacts/runs/method-transfer/v2/dataset/expanded-package.json',
 'old_quarantine':'artifacts/runs/method-transfer/v1/dataset/package.json',
 'old_manifest':'artifacts/runs/method-transfer/v2/dataset/prepared/manifest.json',
 'older_manifest':'artifacts/runs/standard-dataset/v1/prepared/manifest.json'}
 inputs={k:bound(root,v) for k,v in paths.items()}
 cfg={'schema':'jungle-scale-dataset-protocol-v1','record_date':'2026-12-02','inputs':inputs,
 'output':'artifacts/runs/f1-data-scale/v1/dataset','protected_packages':['old_standard','old_transfer','old_quarantine'],
 'generation':{'seed':73120500,'profiles':[['random','random'],['hand','hand'],['f1','hand'],['hand','f1']],
 'games_per_profile':{'train':72,'dev':8,'confirmation':8},'epsilon':.2,'anchors_per_game':6,'public_prefix_plies':16,'search_nodes':100000},
 'min_components':{'train':250,'dev':24,'confirmation':24},
 'limits':{'generation_seconds':900,'label_seconds':18000,'artifact_bytes':2000000000},
 'scope':'same old F1/hand/random policies and fixed 64-visit V201 labels; old TRAIN548 reused in A/B/C and older TRAIN399 in B/C, old dev/confirmation labels prohibited; fresh dev and confirmation'}
 create(root/'configs/experiments/f1-scale-dataset-v1.json',cfg)
elif a.action=='labels':
 cfg=json.loads((root/'configs/experiments/f1-scale-dataset-v1.json').read_text())
 cfg['inputs']['generated_package']=bound(root,base/'dataset/package.json')
 create(root/'configs/experiments/f1-scale-labels-v1.json',cfg)
elif a.action=='prepare':
 cfg=json.loads((root/'configs/experiments/f1-scale-labels-v1.json').read_text())
 cfg['inputs']['labels_report']=bound(root,base/'dataset/labels.json')
 cfg['inputs']['expanded_package']=bound(root,base/'dataset/expanded-package.json')
 cfg['inputs']['compact_responses']=bound(root,base/'dataset/compact-responses.json')
 cfg['reuse']={'anchors_per_game':6,'A_effective_rows':548,'older_compatible_effective_rows':399,'older_included_effective_rows':276}
 cfg['scope']='fixed F1-H64 and fixed 64-visit teacher; A548 reused unchanged; older399 compatible labels filtered by metadata to276 at six anchors per game; total824 reused; old dev/confirmation labels prohibited'
 create(root/'configs/experiments/f1-scale-prepare-v2.json',cfg)
elif a.action=='training':
 audit=json.loads((base/'dataset/audit.json').read_text())
 if not audit['ready_for_training']:raise ValueError('data gate failed')
 inputs={k:bound(root,base/'dataset'/v) for k,v in [('manifest','prepared/manifest.json'),('audit','audit.json'),('levels','prepared/levels.json'),('decisions','prepared/decisions.json')]}
 cfg={'schema':'jungle-scale-training-protocol-v1','record_date':'2026-12-02','inputs':inputs,'levels':['A','B','C'],
 'spec':{'input':'full','hidden':64,'schema':FEATURE_SCHEMA},'seeds':[1729,1730,1731],
 'training':{'learning_rate':.001,'batch_size':64,'threads':2,'epochs':[0,1,2,4,8,12,16,24,32,48,64]},
 'sampling':'full epoch shuffle without replacement; ceil(N/64) balanced batches; nominal gradient denominator64; equal component weights normalized from all train rows',
 'selection':'earliest strict minimum common new-dev equal-component teacher KL, including epoch0; no adaptive extension',
 'output':'artifacts/runs/f1-data-scale/v1/training','limits':{'seconds':600,'artifact_bytes':200000000}}
 create(root/'configs/experiments/f1-scale-training-v1.json',cfg)
else:
 train_protocol=root/'configs/experiments/f1-scale-training-v1.json'
 report=json.loads((base/'training/result.json').read_text());verification=json.loads((base/'training/verification.json').read_text())
 from jungle_nnue.data.development import sha256_file
 if (not verification['passed'] or report['confirmation_opened']
     or verification['result_sha256']!=sha256_file(base/'training/result.json')
     or report['protocol_sha256']!=sha256_file(train_protocol)):
  raise ValueError('training freeze gate or current verification association failed')
 models=[]
 for trial in report['trials']:
  item={k:trial[k] for k in ('condition','level','seed','selected_epoch','selected_step','path','sha256','checkpoint_path','checkpoint_sha256','initial_sha256','selected_sha256','parameters','protocol_sha256')}
  models.append(item)
 target={k:bound(root,base/'dataset'/v) for k,v in [('manifest','prepared/manifest.json'),('structure','prepared/confirmation-structure.json'),('package','expanded-package.json')]}
 manifest=json.loads((root/target['manifest']['path']).read_text());rows=load(root,manifest)['train'];mass=sum(r['weight'] for r in rows)
 freeze={'schema':'jungle-method-transfer-freeze-v1','record_date':'2026-12-02','experiment':'F1 data scale',
 'confirmation_opened':False,'target_inputs':target,'models':models,
 'training_inputs':[bound(root,train_protocol),bound(root,base/'training/result.json'),bound(root,base/'training/verification.json'),bound(root,base/'dataset/prepared/levels.json')],
 'train_prior':[sum(r['weight']*r['target_wld'][i] for r in rows)/mass for i in range(3)],'no_seed_selection':True}
 freeze_path=root/'docs/experiments/f1-data-scale/frozen-models.json';create(freeze_path,freeze)
 common={'schema':'jungle-method-transfer-evaluation-protocol-v1','record_date':'2026-12-02',
 'inputs':{**target,'freeze':bound(root,freeze_path),'teacher_protocol':bound(root,'configs/experiments/teacher-v2-v1.json')},
 'conditions':['scale-A','scale-B','scale-C'],'seeds':[1729,1730,1731]}
 structure=json.loads((root/target['structure']['path']).read_text())
 confirm={**common,'candidate_count':len(structure),'visits':64,'teacher_seconds':3600,'artifact_bytes':250000000,
 'teacher_batch_name':'f1-scale-v1-confirmation','output':'artifacts/runs/f1-data-scale/v1/confirmation'}
 create(root/'configs/experiments/f1-scale-confirmation-v1.json',confirm)
 package=json.loads((root/target['package']['path']).read_text());openings=[]
 for pi in range(4):
  openings += [e['id'] for e in package['games'] if e['id'].startswith(f'fs1-p{pi}-') and package['split_plan']['assignments'].get(e['id'],{}).get('role')=='confirmation'][:2]
 if len(openings)!=8:raise ValueError('paired opening support failed')
 match={**common,'evaluators':{'A':'scale-A','B':'scale-B','C':'scale-C'},'opening_episode_ids':openings,
 'pairs':[['A','handcrafted'],['B','handcrafted'],['C','handcrafted'],['C','A']],
 'match_seconds':3600,'match_nodes':100000000,'verification_seconds':1800,'safety_factor':2.,
 'output':'artifacts/runs/f1-data-scale/v1/matches','cost_archive':'docs/experiments/f1-data-scale/match-cost.json'}
 create(root/'configs/experiments/f1-scale-matches-v1.json',match)
 effects={'record_date':'2026-12-02','pairs':[['scale-B','scale-A'],['scale-C','scale-A'],['scale-C','scale-B']],
 'metrics':['teacher_kl','same_inventory_teacher_utility_regret'],'bootstrap_samples':10000,'seed':6412,
 'family_percentiles':[.004166666666666667,.9958333333333333],
 'success':'report all six paired intervals; static improvement requires KL upper bound below0; ranking/chess agreement separate; no Elo/human claim'}
 create(root/'docs/experiments/f1-data-scale/analysis-protocol.json',effects)
print(a.action,'protocol prepared; execution not started')
