#!/usr/bin/env python3
"""Independently recompute saved development predictions; never open test C."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()


def score(rows,probabilities):
    if len(rows)!=len(probabilities): raise ValueError('row count mismatch')
    totals=defaultdict(lambda:[0.,0.])
    ce_sum=correct=brier=weight=0.
    for r,p in zip(rows,probabilities):
        if len(p)!=3 or any(not math.isfinite(v) or v<0 or v>1 for v in p) or abs(sum(p)-1)>2e-6:
            raise ValueError('invalid probability vector')
        target=r['target_wld'].index(1)
        loss=-math.log(max(p[target],1e-12))
        w=r['weight']
        ce_sum+=w*loss
        correct+=w*(max(range(3),key=lambda k:p[k])==target)
        brier+=w*sum((p[k]-(k==target))**2 for k in range(3))
        weight+=w
        totals[r['group_id']][0]+=w*loss
        totals[r['group_id']][1]+=w
    grouped={g:ce/w for g,(ce,w) in totals.items()}
    return {'cross_entropy':ce_sum/weight,'accuracy':correct/weight,'brier_sum_3_classes':brier/weight,
            'equal_group_cross_entropy':statistics.mean(grouped.values()),'rows':len(rows),'groups':len(totals),'weight_sum':weight},grouped,


def class_errors(rows,probabilities):
    totals=defaultdict(float)
    for r in rows: totals[r['group_id']]+=r['weight']
    classes=defaultdict(lambda:[0.,0.,0.,0.])
    for r,p in zip(rows,probabilities):
        target=r['target_wld'].index(1)
        mass=r['weight']/totals[r['group_id']]/len(totals)
        wrong=max(range(3),key=lambda k:p[k])!=target
        cell=classes[('win','loss','draw')[target]]
        cell[0]+=mass
        cell[1]+=-mass*math.log(max(p[target],1e-12))
        cell[2]+=mass*wrong
        cell[3]+=mass*(wrong and max(p)>.9)
    return {k:{'group_mass':v[0],'ce_within_class':v[1]/v[0],
               'error_rate_within_class':v[2]/v[0],'high_confidence_wrong_mass':v[3]} for k,v in classes.items()}


def verify(run,dataset,output,*,pairs=None,quiet=False,splits=('small','medium','dev')):
    tick=time.perf_counter()
    result=json.loads((run/'result.json').read_text())
    if sha(dataset/'manifest.json')!=result['protocol']['dataset_manifest_sha256']:
        raise ValueError('dataset manifest mismatch')
    manifest=json.loads((dataset/'manifest.json').read_text())
    rows={}
    for split in splits:
        p=dataset/(split+'.jsonl')
        if sha(p)!=manifest['splits'][split]['sha256']: raise ValueError('data changed')
        rows[split]=[json.loads(s) for s in p.read_text().splitlines()]
    max_error=0.
    vectors=0
    selected={}
    selected_class_errors={}
    for trial in result['trials']:
        folder=run/trial['directory']
        for name,info in trial['artifacts'].items():
            p=folder/name
            if p.stat().st_size!=info['bytes'] or sha(p)!=info['sha256']: raise ValueError('artifact changed')
        with gzip.open(folder/'dev-curve.jsonl.gz','rt') as f:
            curve=[json.loads(line) for line in f]
        if [r['step'] for r in curve]!=result['protocol']['training']['checkpoints']:
            raise ValueError('checkpoint sequence mismatch')
        computed=[]
        for record,entry in zip(curve,trial['history']):
            actual,_=score(rows['dev'],record['probabilities'])
            max_error=max(max_error,max(abs(v-entry['metrics']['dev'][k]) for k,v in actual.items()))
            computed.append((actual['equal_group_cross_entropy'],record['step']))
            vectors+=len(rows['dev'])
        best=min(computed,key=lambda x:x[0])[1]
        if best!=trial['selected_step']: raise ValueError('best checkpoint selection mismatch')
        for split,key in (('train',trial['level']),('dev','dev')):
            with gzip.open(folder/(split+'-selected.jsonl.gz'),'rt') as f: p=json.load(f)['probabilities']
            actual,groups=score(rows[key],p)
            max_error=max(max_error,max(abs(v-trial['final_metrics'][split][k]) for k,v in actual.items()))
            vectors+=len(rows[key])
            if split=='dev':
                expected=next(r['probabilities'] for r in curve if r['step']==best)
                if p!=expected: raise ValueError('selected state differs from chosen dev trajectory')
                selected[trial['level'],trial['model_id'],trial['seed']]=groups
                selected_class_errors[trial['directory']]=class_errors(rows['dev'],p)
    if max_error>1e-7: raise ValueError(f'metric difference {max_error}')
    comparisons=[]
    if pairs is None:
        pairs=[]
        for level in ('small','medium'):
            pairs.extend([((level,'shared-h64'),(level,'f1-h64')),((level,'shared-h64'),(level,'f1-h72'))])
        for model in ('f1-h64','shared-h64','f1-h72'):
            pairs.append((('medium',model),('small',model)))
        for model in ('context-linear','context-h64','presence-h64','board-h64'):
            pairs.append((('small',model),('small','f1-h64')))
    groups=sorted({r['group_id'] for r in rows['dev']})
    for first,second in pairs:
        seed_diffs=[]
        deltas=[]
        for seed in result['protocol']['seeds']:
            differences=[selected[*first,seed][g]-selected[*second,seed][g] for g in groups]
            seed_diffs.append(statistics.mean(differences))
        for g in groups:
            deltas.append(statistics.mean(selected[*first,seed][g]-selected[*second,seed][g] for seed in result['protocol']['seeds']))
        rng=random.Random(9271)
        bootstrap=sorted(sum(deltas[rng.randrange(len(deltas))] for _ in deltas)/len(deltas) for _ in range(2000))
        comparisons.append({'first':first,'second':second,'difference':statistics.mean(deltas),
            'seed_differences':seed_diffs,'exploratory_dev_95_interval':[bootstrap[49],bootstrap[1949]]})
    report={'max_metric_difference':max_error,'probability_vectors_checked':vectors,'trials_checked':len(result['trials']),
            'result_sha256':sha(run/'result.json'),'dataset_manifest_sha256':sha(dataset/'manifest.json'),
            'comparisons':comparisons,'selected_dev_class_errors':selected_class_errors,'scope':'reused dev D, intervals descriptive after selection; no test C reading',
            'test_files_opened':False,'elapsed_seconds':time.perf_counter()-tick}
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    if not quiet:
        print({k:v for k,v in report.items() if k!='comparisons'})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    verify(args.run,args.dataset,args.output)
