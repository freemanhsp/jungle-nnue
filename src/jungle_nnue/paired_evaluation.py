"""Freeze the complete paired matrix, then perform its first E evaluation."""
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import random
import statistics
import subprocess
import time
import torch
from .data.development import sha256_file
from .data.paired_supervision import checked_json
from .data.supervision_study import committed_config, provenance, write_json
from .paired_metrics import score
from .paired_training import (CHECKPOINT_SCHEMA,build_tensors,make_model,numpy_probabilities)
from .training import read_split

FREEZE_SCHEMA='jungle-paired-freeze-v1'


def frozen_assets(root,config):
    """All asset checks complete before any holdout file can be opened."""
    folder=root/config['training_run']
    trained=checked_json(folder/'result.json',config['training_result_sha256'])
    audited=checked_json(folder/'verification.json',config['training_verification_sha256'])
    if (not audited['passed'] or audited['training_result_sha256']!=config['training_result_sha256']
            or audited['verified_trials']!=30 or trained['e_opened'] or len(trained['trials'])!=30):
        raise ValueError('training/verification gate failed')
    manifest=checked_json(root/config['dataset']/'manifest.json',config['dataset_manifest_sha256'])
    if not manifest['feasibility']['passed']: raise ValueError('dataset feasibility failed')
    if trained['protocol']['dataset_manifest_sha256']!=config['dataset_manifest_sha256']:
        raise ValueError('training dataset differs')
    for path,digest in trained['provenance']['code_sha256'].items():
        if sha256_file(root/path)!=digest: raise ValueError('training code changed after run')
    assets=[]
    for t in trained['trials']:
        checkpoint=folder/t['directory']/'selected.pt'; result=folder/t['directory']/'result.json'
        expected=t['artifacts']['selected.pt']
        if sha256_file(checkpoint)!=expected['sha256'] or checkpoint.stat().st_size!=expected['bytes']:
            raise ValueError('selected checkpoint changed')
        if json.loads(result.read_text())!=t: raise ValueError('trial result changed')
        assets.append({'condition':t['model_id']+'-'+t['target'],'seed':t['seed'],'spec':t['spec'],
            'selected_step':t['selected_step'],'checkpoint':checkpoint.relative_to(root).as_posix(),
            'sha256':expected['sha256'],'bytes':expected['bytes'],
            'trial_result_sha256':sha256_file(result)})
    return trained,manifest,assets


def freeze(root,protocol):
    cfg=committed_config(root,protocol)
    if cfg['experiment_id']!='paired-supervision-confirmation-v1': raise ValueError('unknown confirmation')
    path=root/cfg['freeze_output']
    if path.exists(): raise ValueError('preserve existing freeze')
    trained,manifest,assets=frozen_assets(root,cfg)
    confirmation=trained['protocol']['confirmation']
    if cfg['confirmation']!=confirmation: raise ValueError('confirmation changed since training binding')
    result={'schema':FREEZE_SCHEMA,'protocol':cfg,'provenance':provenance(root,protocol),
            'models':assets,'D_selected_nnue_condition':trained['D_selected_nnue_condition'],
            'dataset_splits':manifest['splits'],'confirmation':confirmation,
            'e_opened':False,'created_utc':datetime.now(timezone.utc).isoformat()}
    path.parent.mkdir(parents=True,exist_ok=True); write_json(path,result); return result


def primary_effects(group_losses,confirmation):
    if not group_losses or any(not seeds for seeds in group_losses.values()):
        raise ValueError('empty comparison')
    expected=set(next(iter(next(iter(group_losses.values())).values())))
    if not expected or any(set(values)!=expected for seeds in group_losses.values() for values in seeds.values()):
        raise ValueError('comparison seed groups differ')
    conditions={condition:{g:statistics.mean(per_seed[g] for per_seed in seeds.values())
                          for g in next(iter(seeds.values()))} for condition,seeds in group_losses.items()}
    group_ids=sorted(next(iter(conditions.values())))
    if any(set(v)!=set(group_ids) for v in conditions.values()): raise ValueError('comparison groups differ')
    differences={e['id']:[sum(c*conditions[k][g] for k,c in e['terms'].items()) for g in group_ids]
                 for e in confirmation['effects']}
    samples={k:[] for k in differences}; rng=random.Random(confirmation['seed'])
    for _ in range(confirmation['resamples']):
        ids=rng.choices(range(len(group_ids)),k=len(group_ids))
        for k,values in differences.items(): samples[k].append(sum(values[i] for i in ids)/len(ids))
    lo,hi=confirmation['family_indices']
    output={}
    for k,values in differences.items():
        draws=sorted(samples[k]); interval=[draws[lo],draws[hi]]
        output[k]={'mean_group_ce_difference':statistics.mean(values),'family_interval':interval,
                   'supports_negative_effect':interval[1]<0}
    return output


def evaluate(root,protocol,freeze_path):
    cfg=committed_config(root,protocol)
    relative=freeze_path.resolve().relative_to(root.resolve()).as_posix()
    if subprocess.check_output(['git','show','HEAD:'+relative],cwd=root)!=freeze_path.read_bytes():
        raise ValueError('freeze must be committed before first E access')
    frozen=json.loads(freeze_path.read_text())
    if frozen['schema']!=FREEZE_SCHEMA or frozen['protocol']!=cfg or frozen['e_opened']:
        raise ValueError('freeze/protocol mismatch')
    for p,digest in frozen['provenance']['code_sha256'].items():
        if sha256_file(root/p)!=digest: raise ValueError('frozen prediction code changed')
    if frozen['provenance']['protocol_sha256']!=sha256_file(protocol): raise ValueError('frozen protocol changed')
    trained,manifest,assets=frozen_assets(root,cfg)
    if assets!=frozen['models'] or trained['D_selected_nnue_condition']!=frozen['D_selected_nnue_condition']:
        raise ValueError('frozen models/selection changed')
    output=root/cfg['evaluation_output']
    if output.exists(): raise ValueError('preserve first E output, including incomplete attempts')
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'started.json',{'freeze_sha256':sha256_file(freeze_path),
        'git_head':provenance(root,protocol)['git_head'],'started_utc':datetime.now(timezone.utc).isoformat()})
    tick=time.perf_counter(); dataset=root/cfg['dataset']
    rows=read_split(dataset/'e.jsonl',manifest['splits']['e'])
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    trials=[]; grouped=defaultdict(dict)
    # Cache each fixed representation once. No prediction/quality-dependent changes.
    cache={spec:build_tensors(rows,spec)[0] for spec in {a['spec']['schema'] for a in assets}}
    for asset in assets:
        checkpoint=torch.load(root/asset['checkpoint'],map_location='cpu',weights_only=True)
        if checkpoint['schema']!=CHECKPOINT_SCHEMA or checkpoint['spec']!=asset['spec'] or checkpoint['selected_step']!=asset['selected_step']:
            raise ValueError('unexpected checkpoint interpretation')
        model=make_model(asset['spec']); model.load_state_dict(checkpoint['state'])
        p=numpy_probabilities(model,cache[asset['spec']['schema']]).tolist()
        metrics,per_group=score(rows,p)
        grouped[asset['condition']][str(asset['seed'])]={g:v['hard_ce'] for g,v in per_group.items()}
        path=output/f'{asset["condition"]}-seed{asset["seed"]}.jsonl.gz'
        with gzip.open(path,'wt') as stream: json.dump({'probabilities':p},stream,separators=(',',':'))
        trials.append({'condition':asset['condition'],'seed':asset['seed'],'selected_step':asset['selected_step'],
            'metrics':metrics,'prediction':{'path':path.name,'sha256':sha256_file(path),'bytes':path.stat().st_size}})
        print('E',asset['condition'],asset['seed'],'hard CE',round(metrics['group']['hard_ce'],6),flush=True)
    summaries=[]
    for condition in sorted(grouped):
        chosen=[t for t in trials if t['condition']==condition]
        summaries.append({'condition':condition,'seeds':[t['seed'] for t in chosen],
            'metrics':{kind:{k:statistics.mean(t['metrics'][kind][k] for t in chosen) for k in chosen[0]['metrics'][kind]}
                       for kind in ('group','row')}})
    effects=primary_effects(grouped,frozen['confirmation'])
    train=read_split(dataset/'train.jsonl',manifest['splits']['train']); totals=defaultdict(float)
    for r in train: totals[r['group_id']]+=r['weight']
    priors={}
    for kind in ('row','group'):
        w=[r['weight'] if kind=='row' else r['weight']/totals[r['group_id']] for r in train]
        priors[kind]=[sum(m*r['target_wld'][c] for m,r in zip(w,train))/sum(w) for c in range(3)]
    baselines={name:score(rows,[p]*len(rows))[0] for name,p in {'uniform':[1/3]*3,**priors}.items()}
    source_search=score(rows,[r['search_wld'] for r in rows])[0]
    result={'schema_version':1,'protocol':cfg,'freeze_sha256':sha256_file(freeze_path),
            'provenance':provenance(root,protocol),'trials':trials,'summaries':summaries,'primary_effects':effects,
            'D_selected_nnue_condition':frozen['D_selected_nnue_condition'],
            'shared_improvement_confirmed':effects['shared_vs_f1_soft']['supports_negative_effect'] and effects['shared_vs_capacity_soft']['supports_negative_effect'],
            'baselines':baselines,'training_priors':priors,'source_search_descriptive':source_search,
            'rows':len(rows),'groups':len(grouped[next(iter(grouped))]['1729']),
            'elapsed_seconds':time.perf_counter()-tick,'first_e_evaluation':True,'old_test_opened':False,
            'inference_backend':'independent float64 NumPy forward validated on train/D; CPU2, no additional Torch E inference',
            'completed_utc':datetime.now(timezone.utc).isoformat()}
    write_json(output/'result.json',result); return result
