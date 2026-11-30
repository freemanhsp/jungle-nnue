#!/usr/bin/env python3
"""Audit saved D curves/selected outputs independently; no Torch or E reads."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from jungle_nnue.data.development import sha256_file
from jungle_nnue.holdout import assess


def probabilities(path):
    with gzip.open(path,'rt') as stream: return json.load(stream)['probabilities']


def auxiliary(rows,p):
    cells=defaultdict(lambda:[0.,defaultdict(float)])
    for r,pred in zip(rows,p):
        soft=r['search_wld']; y=r['target_wld']; w=r['weight']; v=pred[0]-pred[1]
        entropy=-sum(q*math.log(q) for q in soft if q)
        ce=-sum(q*math.log(max(x,1e-12)) for q,x in zip(soft,pred))
        values={'hard_ce':-sum(q*math.log(max(x,1e-12)) for q,x in zip(y,pred)),
                'accuracy':float(max(range(3),key=lambda c:pred[c])==y.index(1)),
                'brier':sum((q-x)**2 for q,x in zip(y,pred)),
                'hard_wl_mse':(v-y[0]+y[1])**2,'soft_ce':ce,'teacher_kl':ce-entropy,
                'teacher_wl_mse':(v-soft[0]+soft[1])**2}
        cell=cells[r['group_id']]; cell[0]+=w
        for k,x in values.items(): cell[1][k]+=w*x
    group={k:sum(v[k]/w for w,v in cells.values())/len(cells) for k in values}
    row={k:sum(v[k] for w,v in cells.values())/sum(w for w,v in cells.values()) for k in values}
    return {'group':group,'row':row}


def verify(folder):
    result=json.loads((folder/'result.json').read_text()); cfg=result['protocol']
    dataset=ROOT/cfg['dataset']; manifest=json.loads((dataset/'manifest.json').read_text())
    assert sha256_file(dataset/'manifest.json')==cfg['dataset_manifest_sha256']
    rows={s:[json.loads(l) for l in (dataset/(s+'.jsonl')).read_text().splitlines()] for s in ('train','dev')}
    for s in rows: assert sha256_file(dataset/(s+'.jsonl'))==manifest['splits'][s]['sha256']
    assert not result['e_opened'] and not result['old_test_opened'] and len(result['trials'])==30
    expected={(m['id'],t,s) for m in cfg['models'] for t in cfg['targets'] for s in cfg['seeds']}
    assert {(t['model_id'],t['target'],t['seed']) for t in result['trials']}==expected
    maximum=0.; curve_rows=0; selected_rows=0
    def compare(a,b):
        nonlocal maximum
        error=abs(a-b); maximum=max(maximum,error)
        assert error<1e-10,(a,b,error)
    for trial in result['trials']:
        path=folder/trial['directory']; spec=next(m for m in cfg['models'] if m['id']==trial['model_id'])
        assert trial['spec']==spec['spec'] and trial['parameter_count']==spec['parameters']
        saved=json.loads((path/'result.json').read_text()); assert saved==trial
        for name,stats in trial['artifacts'].items():
            assert sha256_file(path/name)==stats['sha256'] and (path/name).stat().st_size==stats['bytes']
        assert trial['restored_max_probability_error']==0 and trial['numpy_max_probability_error']<=1e-5
        curve=[]
        with gzip.open(path/'dev-curve.jsonl.gz','rt') as stream:
            for line,history in zip(stream,trial['history'],strict=True):
                entry=json.loads(line); assert entry['step']==history['step']
                score,_=assess(rows['dev'],entry['probabilities'])
                compare(score['equal_group_cross_entropy'],history['metrics']['dev']['equal_group_cross_entropy'])
                curve.append((entry['step'],score['equal_group_cross_entropy'])); curve_rows+=len(rows['dev'])
        assert [x[0] for x in curve]==cfg['training']['checkpoints']
        assert min(curve,key=lambda x:x[1])[0]==trial['selected_step']
        for s in rows:
            p=probabilities(path/(s+'-selected.jsonl.gz')); score,_=assess(rows[s],p); extra=auxiliary(rows[s],p)
            paired=trial['paired_metrics'][s]; selected_rows+=len(rows[s])
            for k in ('cross_entropy','accuracy','brier_sum_3_classes','equal_group_cross_entropy'):
                compare(score[k],trial['final_metrics'][s][k])
            compare(score['equal_group_cross_entropy'],paired['group']['hard_ce'])
            for a,b in (('cross_entropy','hard_ce'),('accuracy','accuracy'),('brier_sum_3_classes','brier')):
                compare(score[a],paired['row'][b])
            for kind in extra:
                for k,v in extra[kind].items(): compare(v,paired[kind][k])
        if trial['target']=='soft': assert trial['optimization_target']=='soft'
    for seed in cfg['seeds']:
        assert len({t['minibatch_order_sha256'] for t in result['trials'] if t['seed']==seed})==1
        for model in cfg['models']:
            assert len({t['initial_state_sha256'] for t in result['trials'] if t['seed']==seed and t['model_id']==model['id']})==1
    for summary in result['summaries']:
        chosen=[t for t in result['trials'] if t['model_id']+'-'+t['target']==summary['condition']]
        assert summary['steps']==[t['selected_step'] for t in chosen]
        for s in ('train','dev'):
            for kind in ('group','row'):
                for k,v in summary['metrics'][s][kind].items():
                    compare(v,sum(t['paired_metrics'][s][kind][k] for t in chosen)/3)
    eligible=[s for s in result['summaries'] if s['condition'].startswith(('f1-','shared-'))]
    selected=min(eligible,key=lambda s:(s['metrics']['dev']['group']['hard_ce'],s['condition']))['condition']
    assert result['D_selected_nnue_condition']==selected
    for name,digest in result['provenance']['code_sha256'].items(): assert sha256_file(ROOT/name)==digest
    audit={'passed':True,'training_result_sha256':sha256_file(folder/'result.json'),
           'verified_trials':30,'saved_curve_prediction_rows':curve_rows,'selected_prediction_rows':selected_rows,
           'max_metric_error':maximum,'model_inference':False,'training':False,'e_opened':False,
           'verifier_sha256':sha256_file(Path(__file__))}
    return audit

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'artifacts/runs/paired-supervision/v1')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); r=verify(args.run); args.output.write_text(json.dumps(r,indent=2)+'\n'); print(r)
