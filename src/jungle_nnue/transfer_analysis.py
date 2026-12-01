"""Recompute saved train/dev transfer predictions, selection and coverage."""
from collections import defaultdict
import gzip
import json
import time

import numpy as np

from .data.development import sha256_file
from .data.standard_training_inputs import load
from .data.supervision_study import committed_config
from .features import extract_features, FEATURE_SCHEMA
from .engine.teacher import write_json
from .method_transfer import bindings, scores, decision_sets, summarize


def verify(root,protocol):
    cfg=committed_config(root,protocol);bindings(root,cfg);folder=root/cfg['output']
    target=folder/'verification.json'
    if target.exists(): raise ValueError('preserve transfer verification')
    report=json.loads((folder/'result.json').read_text())
    if report['protocol_sha256']!=sha256_file(protocol): raise ValueError('transfer protocol differs')
    manifest=json.loads((root/cfg['inputs']['manifest']['path']).read_text());rows=load(root,manifest)
    if cfg.get('training_episode_ids'):rows['train']=[r for r in rows['train'] if r['episode_id'] in cfg['training_episode_ids']]
    decisions=json.loads((root/cfg['inputs']['decisions']['path']).read_text())
    ds={s:decision_sets(v,decisions) for s,v in rows.items()}
    expected=[(c,s) for s in cfg['seeds'] for c in cfg['conditions']]
    if [(r['condition'],r['seed']) for r in report['trials']]!=expected: raise ValueError('transfer inventory differs')
    slices={}; checked=[]; vectors=0;selected=[]
    for trial in report['trials']:
        trial_folder=root/trial['path'];trial_folder=trial_folder.parent
        for name,expected_hash in trial.get('files_sha256',{}).items():
            if sha256_file(trial_folder/name)!=expected_hash:raise ValueError('saved training evidence changed')
        for field,hash_field in [('path','sha256'),('checkpoint_path','checkpoint_sha256')]:
            if sha256_file(root/trial[field])!=trial[hash_field]:raise ValueError('transfer model changed')
        curve=json.loads((trial_folder/'curve.json').read_text())
        best=min(curve,key=lambda v:(v['metrics']['dev']['teacher_kl'],v['step']))
        if trial['selected_step']!=best['step']: raise ValueError('earliest minimum selection differs')
        selected.append({'condition':trial['condition'],'seed':trial['seed'],'step':best['step'],
                         'last_step':curve[-1]['step'],'last_train_kl':curve[-1]['metrics']['train']['teacher_kl'],
                         'last_dev_kl':curve[-1]['metrics']['dev']['teacher_kl']})
        for split in ('train','dev'):
            with gzip.open(trial_folder/(split+'-predictions.json.gz'),'rt') as stream:saved=json.load(stream)
            if saved['ids']!=[r['id'] for r in rows[split]]:raise ValueError('prediction row order differs')
            actual=scores(rows[split],saved['probabilities'],ds[split])
            if actual!=trial[split]:raise ValueError('independent saved metric differs')
            vectors+=len(rows[split])
            if split=='dev':
                result={}
                for label,predicate in [('pieces-01-08',lambda r:sum(bool(x) for x in r['board'])<=8),
                                        ('pieces-09-12',lambda r:8<sum(bool(x) for x in r['board'])<=12),
                                        ('pieces-13-16',lambda r:sum(bool(x) for x in r['board'])>12),
                                        ('turn-17-63',lambda r:r['position']['ply']<64),
                                        ('turn-64-127',lambda r:64<=r['position']['ply']<128),
                                        ('turn-128plus',lambda r:r['position']['ply']>=128)]:
                    indices=[i for i,r in enumerate(rows[split]) if predicate(r)]
                    if indices:result[label]=scores([rows[split][i] for i in indices],[saved['probabilities'][i] for i in indices],[])['metrics']
                slices[trial['condition']+f'-seed{trial["seed"]}']=result
        checked.append(trial)
    if summarize(checked)!=report['summary']:raise ValueError('summary differs')
    support=defaultdict(set)
    for row in rows['train']:
        for i in extract_features(row,FEATURE_SCHEMA).active_ids:support[i].add(row['group_id'])
    dev_features=[extract_features(row,FEATURE_SCHEMA).active_ids for row in rows['dev']]
    coverage={'train_active_positions':sum(i<1008 for i in support),
              'dev_active_positions':len(set().union(*[set(ids) for ids in dev_features])),
              'dev_rows_any_unseen':sum(any(i not in support for i in ids) for ids in dev_features),
              'train_position_support_le2':sum(0<len(g)<=2 for i,g in support.items() if i<1008)}
    paired={}
    names=cfg['conditions']
    for a in names:
        for b in names:
            if a>=b:continue
            left=[r['dev']['metrics']['per_component'] for r in checked if r['condition']==a]
            right=[r['dev']['metrics']['per_component'] for r in checked if r['condition']==b]
            groups=set.intersection(*(set(v) for v in [*left,*right]))
            delta={g:float(np.mean([v[g]['teacher_kl'] for v in left])-np.mean([v[g]['teacher_kl'] for v in right])) for g in sorted(groups)}
            paired[a+' minus '+b]={'mean_difference':float(np.mean(list(delta.values()))),'component_differences':delta,
                                   'first_lower_components':sum(v<0 for v in delta.values()),'components':len(delta)}
    result={'result_sha256':sha256_file(folder/'result.json'),'probability_vectors':vectors,'trials':len(checked),
            'selected_and_last':selected,'dev_slices':slices,'paired_dev':paired,'feature_coverage':coverage,
            'metrics_recomputed':True,'training_repeated':False,'inference_repeated':False,'confirmation_opened':False}
    write_json(target,result);return result
