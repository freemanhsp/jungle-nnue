#!/usr/bin/env python3
"""Independently audit saved first-E outputs and six fixed paired intervals."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from jungle_nnue.data.development import sha256_file
from jungle_nnue.holdout import assess
from verify_paired_training import auxiliary


def verify(folder,frozen_path):
    result=json.loads((folder/'result.json').read_text()); frozen=json.loads(frozen_path.read_text())
    assert sha256_file(frozen_path)==result['freeze_sha256']
    assert result['protocol']==frozen['protocol'] and result['D_selected_nnue_condition']==frozen['D_selected_nnue_condition']
    assert result['first_e_evaluation'] and not result['old_test_opened']
    cfg=result['protocol']; dataset=ROOT/cfg['dataset']; manifest=json.loads((dataset/'manifest.json').read_text())
    assert sha256_file(dataset/'manifest.json')==cfg['dataset_manifest_sha256']
    path=dataset/'e.jsonl'; assert sha256_file(path)==manifest['splits']['e']['sha256']
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    assert len(rows)==result['rows'] and len({r['group_id'] for r in rows})==result['groups']
    maximum=0.; computed={}; predictions=0
    def compare(a,b):
        nonlocal maximum
        delta=abs(a-b); maximum=max(maximum,delta); assert delta<1e-10,(a,b,delta)
    for trial,asset in zip(result['trials'],frozen['models'],strict=True):
        assert (trial['condition'],trial['seed'],trial['selected_step'])==(asset['condition'],asset['seed'],asset['selected_step'])
        assert sha256_file(ROOT/asset['checkpoint'])==asset['sha256']
        path=folder/trial['prediction']['path']; assert sha256_file(path)==trial['prediction']['sha256']
        assert path.stat().st_size==trial['prediction']['bytes']
        with gzip.open(path,'rt') as stream: p=json.load(stream)['probabilities']
        hard,groups=assess(rows,p); values=auxiliary(rows,p); predictions+=len(p)
        for kind in ('group','row'):
            for k,v in values[kind].items(): compare(v,trial['metrics'][kind][k])
        compare(hard['equal_group_cross_entropy'],trial['metrics']['group']['hard_ce'])
        # assess returns per-component scalar hard CE, independent of Torch/paired metrics.
        computed.setdefault(trial['condition'],{})[str(trial['seed'])]=groups
    for summary in result['summaries']:
        chosen=[t for t in result['trials'] if t['condition']==summary['condition']]
        assert sorted(t['seed'] for t in chosen)==[1729,1730,1731]
        for kind in ('group','row'):
            for k,v in summary['metrics'][kind].items(): compare(v,sum(t['metrics'][kind][k] for t in chosen)/3)
    group_ids=sorted(next(iter(next(iter(computed.values())).values())))
    means={k:{g:sum(d[g] for d in seeds.values())/3 for g in group_ids} for k,seeds in computed.items()}
    spec=frozen['confirmation']; assert spec==cfg['confirmation']
    assert spec['family_indices']==[41,9957] and spec['resamples']==10000 and spec['seed']==3952
    diffs={e['id']:[sum(means[k][g]*coefficient for k,coefficient in e['terms'].items()) for g in group_ids]
           for e in spec['effects']}
    rng=random.Random(3952); samples={k:[] for k in diffs}
    for _ in range(10000):
        ids=rng.choices(range(len(group_ids)),k=len(group_ids))
        for k,values in diffs.items(): samples[k].append(sum(values[i] for i in ids)/len(ids))
    for k,values in diffs.items():
        stored=result['primary_effects'][k]; compare(sum(values)/len(values),stored['mean_group_ce_difference'])
        draws=sorted(samples[k]); interval=[draws[41],draws[9957]]
        for a,b in zip(interval,stored['family_interval']): compare(a,b)
        assert stored['supports_negative_effect']==(interval[1]<0)
    assert result['shared_improvement_confirmed']==(result['primary_effects']['shared_vs_f1_soft']['supports_negative_effect'] and result['primary_effects']['shared_vs_capacity_soft']['supports_negative_effect'])
    train_path=dataset/'train.jsonl'
    assert sha256_file(train_path)==manifest['splits']['train']['sha256']
    train=[json.loads(line) for line in train_path.read_text().splitlines()]
    mass=defaultdict(float)
    for r in train: mass[r['group_id']]+=r['weight']
    for kind in ('row','group'):
        weights=[r['weight'] if kind=='row' else r['weight']/mass[r['group_id']] for r in train]
        for c in range(3):
            compare(sum(w*r['target_wld'][c] for w,r in zip(weights,train))/sum(weights),result['training_priors'][kind][c])
    for name,p in {**result['training_priors'],'uniform':[1/3]*3}.items():
        values=auxiliary(rows,[p]*len(rows))
        for kind in values:
            for k,v in values[kind].items(): compare(v,result['baselines'][name][kind][k])
    source=auxiliary(rows,[r['search_wld'] for r in rows])
    for kind in source:
        for k,v in source[kind].items(): compare(v,result['source_search_descriptive'][kind][k])
    audit={'passed':True,'evaluation_result_sha256':sha256_file(folder/'result.json'),
        'freeze_sha256':sha256_file(frozen_path),'saved_prediction_rows':predictions,
        'effects_verified':6,'bootstrap_resamples':10000,'max_metric_error':maximum,
        'model_inference':False,'new_training':False,'npz_read':False,'verifier_sha256':sha256_file(Path(__file__))}
    return audit

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'artifacts/runs/paired-supervision/e-v1')
    p.add_argument('--freeze',type=Path,default=ROOT/'docs/experiments/supervision-feature-study/frozen-models.json')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); r=verify(a.run,a.freeze); a.output.write_text(json.dumps(r,indent=2)+'\n'); print(r)
