"""Reviewable bound protocols and candidate freeze, without running experiments."""
import json
from pathlib import Path
from .data.development import sha256_file
from .data.standard_training_inputs import load
from .data.supervision_study import committed_config
from .engine.teacher import write_json


def bound(root,path):
    path=Path(path)
    if not path.is_absolute():path=root/path
    return {'path':path.resolve().relative_to(root.resolve()).as_posix(),'sha256':sha256_file(path)}


def create(path,value):
    if path.exists():raise ValueError('preserve prepared protocol: '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True);write_json(path,value)


def training(root):
    base=root/'artifacts/runs/method-transfer/v2/dataset'
    audit=json.loads((base/'audit.json').read_text())
    if not audit['ready_for_training']:raise ValueError('independent dataset support gate failed')
    manifest=json.loads((base/'prepared/manifest.json').read_text());rows=load(root,manifest)
    source=json.loads((root/'configs/experiments/method-transfer-old-target-v1.json').read_text())
    inputs={k:v for k,v in source['inputs'].items() if k.startswith('source')}
    for key,path in [('manifest',base/'prepared/manifest.json'),('audit',base/'audit.json'),('decisions',base/'prepared/decisions.json')]:inputs[key]=bound(root,path)
    for i,path in enumerate(['src/jungle_nnue/method_transfer.py','src/jungle_nnue/supervision_training.py',
                             'src/jungle_nnue/training.py','src/jungle_nnue/model.py','src/jungle_nnue/features.py',
                             'src/jungle_nnue/data/standard_training_inputs.py']):inputs['code'+str(i)]=bound(root,path)
    cfg={'schema':'jungle-method-transfer-protocol-v1','record_date':'2026-12-01','inputs':inputs,'seeds':[1729,1730,1731],
         'training':{'learning_rate':.001,'batch_size':64,'checkpoints':[0,16,32,64,128,256,512]},
         'limits':{'seconds':300,'artifact_bytes':150000000},'selection':'earliest strict dev equal-component teacher KL minimum; no confirmation labels',
         'match_candidate_rule':'lowest mean dev KL among full source, transfer, transfer-trunk; seed1729 fixed for matches; ties use listed order'}
    full={**cfg,'conditions':['source','scratch-f1','transfer','scratch-presence','transfer-trunk','scratch-trunk'],
          'output':'artifacts/runs/method-transfer/v2/full-target'}
    episodes=sorted({r['episode_id'] for r in rows['train']})
    subset=[e for e in episodes if e.endswith('-g0') or e.endswith('-g1')]
    if len(episodes)!=32 or len(subset)!=16:raise ValueError('predeclared 16/32 independent game inventory differs')
    half={**cfg,'conditions':['scratch-f1','transfer','scratch-presence'],'training_episode_ids':subset,
          'output':'artifacts/runs/method-transfer/v2/half-target'}
    create(root/'configs/experiments/method-transfer-full-target-v2.json',full)
    create(root/'configs/experiments/method-transfer-half-target-v2.json',half)
    return {'full_games':32,'half_games':16,'dev_games':8,'training_started':False}


def freeze(root):
    protocols={level:root/('configs/experiments/method-transfer-'+name+'-target-v2.json') for level,name in [('full','full'),('half','half')]}
    models=[];training_inputs=[];reports={}
    for level,protocol in protocols.items():
        cfg=committed_config(root,protocol);path=root/cfg['output']/'result.json';r=json.loads(path.read_text());reports[level]=r
        if r['protocol_sha256']!=sha256_file(protocol) or r['confirmation_opened']:raise ValueError('training result differs or confirmation opened')
        verification=root/cfg['output']/'verification.json'
        if json.loads(verification.read_text())['result_sha256']!=sha256_file(path):raise ValueError('training result not independently verified')
        training_inputs.extend([bound(root,protocol),bound(root,path),bound(root,verification)])
        for trial in r['trials']:
            asset={k:trial[k] for k in ('seed','selected_step','path','sha256','checkpoint_path','checkpoint_sha256',
                                      'initial_sha256','selected_sha256','parameters','trainable_parameters','optimization_steps_this_run')}
            models.append({**asset,'model_condition':trial['condition'],'condition':level+'-'+trial['condition'],
                           'protocol_sha256':sha256_file(protocol)})
    base=root/'artifacts/runs/method-transfer/v2/dataset';target={key:bound(root,path) for key,path in
        [('manifest',base/'prepared/manifest.json'),('structure',base/'prepared/confirmation-structure.json'),('package',base/'expanded-package.json')]}
    manifest=json.loads((root/target['manifest']['path']).read_text());rows=load(root,manifest)['train'];mass=sum(r['weight'] for r in rows)
    choices=['source','transfer','transfer-trunk'];candidate=min(choices,key=lambda c:reports['full']['summary'][c]['dev']['teacher_kl'])
    document={'schema':'jungle-method-transfer-freeze-v1','record_date':'2026-12-01','confirmation_opened':False,
              'target_inputs':target,'training_inputs':training_inputs,'models':models,
              'train_prior':[sum(r['weight']*r['target_wld'][i] for r in rows)/mass for i in range(3)],
              'match_candidate':'full-'+candidate,'candidate_rule':choices,'no_seed_selection':True}
    freeze_path=root/'docs/experiments/nnue-training-method-transfer/frozen-models.json';create(freeze_path,document)
    conditions=list(dict.fromkeys(r['condition'] for r in models))
    common={'schema':'jungle-method-transfer-evaluation-protocol-v1','record_date':'2026-12-01',
            'inputs':{**target,'freeze':bound(root,freeze_path),'teacher_protocol':bound(root,'configs/experiments/teacher-v2-v1.json')},
            'conditions':conditions,'seeds':[1729,1730,1731]}
    structure=json.loads((root/target['structure']['path']).read_text())
    confirm={**common,'candidate_count':len(structure),'visits':64,'teacher_seconds':1200,'artifact_bytes':200000000,
             'teacher_batch_name':'method-transfer-v2-confirmation','output':'artifacts/runs/method-transfer/v2/confirmation'}
    create(root/'configs/experiments/method-transfer-confirmation-v2.json',confirm)
    package=json.loads((root/target['package']['path']).read_text())
    openings=[e['id'] for e in package['games'] if e['role']=='confirmation'][:4]
    match_inputs={**common['inputs'],'tactical_cases':bound(root,'artifacts/runs/fixed-depth-decisions/v1/cases.json'),
                  'tactical_tables':bound(root,'artifacts/runs/fixed-depth-decisions/v1/tables.jsonl')}
    match={**common,'inputs':match_inputs,'evaluators':{'candidate':'full-'+candidate,'scratch':'full-scratch-f1','trunk':'full-transfer-trunk'},
           'opening_episode_ids':openings,'pairs':[['candidate','scratch'],['candidate','handcrafted'],['scratch','handcrafted'],['trunk','candidate'],['trunk','handcrafted']],
           'match_seconds':1800,'match_nodes':20000000,'verification_seconds':600,'safety_factor':2.,
           'output':'artifacts/runs/method-transfer/v2/matches','cost_archive':'docs/experiments/nnue-training-method-transfer/match-cost.json',
           'tactical_output':'artifacts/runs/method-transfer/v2/tactical','tactical_seconds':600,
           'opening_values_output':'artifacts/runs/method-transfer/v2/opening-values',
           'opening_values_batch':'method-transfer-v2-opening-values','opening_values_seconds':180}
    create(root/'configs/experiments/method-transfer-matches-v2.json',match)
    return {'models':len(models),'match_candidate':'full-'+candidate,'confirmation_started':False}
