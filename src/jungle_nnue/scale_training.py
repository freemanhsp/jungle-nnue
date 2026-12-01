"""Fixed F1-H64 scale study with complete, common exposure epochs."""
import copy
import gzip
import hashlib
import json
import math
import time

import numpy as np
import torch

from .data.development import sha256_file
from .data.standard_training_inputs import load
from .data.supervision_study import committed_config, provenance
from .engine.teacher import write_json
from .inference import CPUModel
from .method_transfer import bindings, decision_sets, scores, summarize
from .standard_training import initialize, export_core, SPECS
from .supervision_training import digest_state, numpy_probabilities
from .training import tensors, equal_group_weights, weighted_loss, export_model


def epoch_batches(n, batch_size, generator):
    if n<1 or batch_size<1:raise ValueError('positive dataset and batch size required')
    order=torch.randperm(n,generator=generator)
    # Balanced partition avoids a tiny final Adam batch; every row is used once.
    return torch.tensor_split(order,math.ceil(n/batch_size))


def earliest_minimum(curve):
    if not curve:raise ValueError('empty learning curve')
    return min(curve,key=lambda r:(r['metrics']['dev']['teacher_kl'],r['epoch']))


def fit_epochs(model,data,groups,settings,seed,observe):
    optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'])
    weights=equal_group_weights(data[2],groups);generator=torch.Generator().manual_seed(seed)
    checkpoints=set(settings['epochs']);steps=seen=0;order_hash=hashlib.sha256()
    observe(0,steps,seen)
    for epoch in range(1,max(checkpoints)+1):
        for indices in epoch_batches(len(groups),settings['batch_size'],generator):
            model.train();optimizer.zero_grad(set_to_none=True)
            loss=weighted_loss(model(*(v[indices] for v in data[0])),data[1][indices],weights[indices],batch_mean=True)
            loss=loss*(len(indices)/settings['batch_size'])
            if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
            loss.backward();optimizer.step();steps+=1;seen+=len(indices);order_hash.update(indices.numpy().tobytes())
        if seen!=epoch*len(groups):raise ValueError('complete exposure accounting differs')
        if epoch in checkpoints:observe(epoch,steps,seen)
    return {'steps':steps,'samples_seen':seen,'order_sha256':order_hash.hexdigest()}


def run(root,protocol):
    cfg=committed_config(root,protocol);bindings(root,cfg)
    if cfg['spec']!=SPECS['f1-h64']:raise ValueError('this experiment freezes F1-H64')
    if not json.loads((root/cfg['inputs']['audit']['path']).read_text())['ready_for_training']:
        raise ValueError('data verification failed')
    manifest=json.loads((root/cfg['inputs']['manifest']['path']).read_text());all_rows=load(root,manifest)
    levels=json.loads((root/cfg['inputs']['levels']['path']).read_text())
    if set(levels)!=set(cfg['levels']) or not(set(levels['A'])<=set(levels['B'])<=set(levels['C'])):
        raise ValueError('nested scale inventory differs')
    ds=json.loads((root/cfg['inputs']['decisions']['path']).read_text())
    output=root/cfg['output'];output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    tick=time.perf_counter();deadline=tick+cfg['limits']['seconds'];trials=[]
    for seed in cfg['seeds']:
        for level in cfg['levels']:
            rows={'train':[r for r in all_rows['train'] if r['group_id'] in levels[level]],'dev':all_rows['dev']}
            if not rows['train']:raise ValueError('empty scale')
            decisions={s:decision_sets(rs,ds) for s,rs in rows.items()}
            condition='scale-'+level;folder=output/(condition+f'-seed{seed}');folder.mkdir()
            model=initialize('f1-h64',seed);initial=digest_state(model)
            data={s:tensors(rs,cfg['spec']['schema']) for s,rs in rows.items()};curve=[];best=None
            def observe(epoch,steps,seen):
                nonlocal best
                if time.perf_counter()>deadline:raise TimeoutError('training budget exceeded')
                entry={'epoch':epoch,'step':steps,'samples_seen':seen,'learning_rate':cfg['training']['learning_rate'],'metrics':{}}
                with torch.no_grad():
                    model.eval()
                    for split in ('train','dev'):
                        p=model(*data[split][0]).softmax(1).numpy().astype(np.float64)
                        entry['metrics'][split]=scores(rows[split],p,decisions[split])['metrics']
                curve.append(entry)
                if best is None or entry['metrics']['dev']['teacher_kl']<best['metric']:
                    best={'epoch':epoch,'step':steps,'metric':entry['metrics']['dev']['teacher_kl'],'state':copy.deepcopy(model.state_dict())}
                write_json(folder/'curve.json',curve)
            trained=fit_epochs(model,data['train'],[r['group_id'] for r in rows['train']],cfg['training'],seed,observe)
            model.load_state_dict(best['state']);model.eval();selected=digest_state(model);results={};max_error=0.
            for split in ('train','dev'):
                p=numpy_probabilities(model,data[split][0]);
                with torch.no_grad():actual=model(*data[split][0]).softmax(1).numpy()
                max_error=max(max_error,float(np.abs(p-actual).max()));results[split]=scores(rows[split],p,decisions[split])
                with gzip.open(folder/(split+'-predictions.json.gz'),'wt') as stream:
                    json.dump({'ids':[r['id'] for r in rows[split]],'probabilities':p.tolist()},stream)
            if max_error>1e-5:raise ValueError('independent full train/dev forward differs')
            torch.save({'schema':'jungle-scale-checkpoint-v1','spec':cfg['spec'],'seed':seed,'level':level,
                'epoch':best['epoch'],'step':best['step'],'model':model.state_dict(),
                'protocol_sha256':sha256_file(protocol),'manifest_sha256':cfg['inputs']['manifest']['sha256']},folder/'selected.pt')
            export_model(folder/'model.json',export_core(model),{'protocol_sha256':sha256_file(protocol),
                'condition':condition,'seed':seed,'step':best['step']})
            portable=CPUModel(json.loads((folder/'model.json').read_text()))
            export_error=0.
            for split in ('train','dev'):
                with gzip.open(folder/(split+'-predictions.json.gz'),'rt') as stream:saved=json.load(stream)
                export_error=max(export_error,max(abs(a-b) for r,p in zip(rows[split],saved['probabilities']) for a,b in zip(portable.predict(r),p)))
            if export_error>1e-5:raise ValueError('portable full input predictions differ')
            result={'condition':condition,'level':level,'seed':seed,'selected_epoch':best['epoch'],'selected_step':best['step'],
                'initial_sha256':initial,'selected_sha256':selected,'parameters':sum(p.numel() for p in model.parameters()),
                'train_rows':len(rows['train']),'dev_rows':len(rows['dev']),'training_components':levels[level],
                'dev_sha256':manifest['splits']['dev']['sha256'],'protocol_sha256':sha256_file(protocol),
                'optimization_steps_this_run':trained['steps'],'optimization_samples_this_run':trained['samples_seen'],
                'order_sha256':trained['order_sha256'],'independent_forward_error':max_error,'export_error':export_error,**results,
                'path':(folder/'model.json').relative_to(root).as_posix(),'sha256':sha256_file(folder/'model.json'),
                'checkpoint_path':(folder/'selected.pt').relative_to(root).as_posix(),'checkpoint_sha256':sha256_file(folder/'selected.pt')}
            result['files_sha256']={p.name:sha256_file(p) for p in folder.iterdir() if p.is_file()}
            write_json(folder/'result.json',result);trials.append(result)
            print('training',level,seed,'epoch',best['epoch'],'devKL',round(result['dev']['metrics']['teacher_kl'],6),flush=True)
    if any(len({r['initial_sha256'] for r in trials if r['seed']==seed})!=1 for seed in cfg['seeds']):
        raise ValueError('cross-scale initial parameters differ')
    report={**provenance(root,protocol),'schema':'jungle-scale-training-result-v1','trials':trials,'summary':summarize(trials),
        'optimization_steps':sum(r['optimization_steps_this_run'] for r in trials),
        'samples_seen':sum(r['optimization_samples_this_run'] for r in trials),'confirmation_opened':False,
        'elapsed_seconds':time.perf_counter()-tick,'epochs':cfg['training']['epochs']}
    report['artifact_bytes']=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    if report['artifact_bytes']>cfg['limits']['artifact_bytes']:raise ValueError('training storage budget exceeded')
    write_json(output/'result.json',report);return report


def verify(root,protocol):
    cfg=committed_config(root,protocol);bindings(root,cfg);output=root/cfg['output'];destination=output/'verification.json'
    if destination.exists():raise ValueError('preserve verification')
    report=json.loads((output/'result.json').read_text());manifest=json.loads((root/cfg['inputs']['manifest']['path']).read_text())
    expected=[(level,seed) for seed in cfg['seeds'] for level in cfg['levels']]
    if [(r['level'],r['seed']) for r in report['trials']]!=expected or report['protocol_sha256']!=sha256_file(protocol):
        raise ValueError('complete nine-model inventory or protocol differs')
    all_rows=load(root,manifest);levels=json.loads((root/cfg['inputs']['levels']['path']).read_text())
    ds=json.loads((root/cfg['inputs']['decisions']['path']).read_text());vectors=0;maximum=0.
    for trial in report['trials']:
        folder=(root/trial['path']).parent;curve=json.loads((folder/'curve.json').read_text())
        for filename,h in trial['files_sha256'].items():
            if sha256_file(folder/filename)!=h:raise ValueError('training artifact changed: '+filename)
        n=trial['train_rows'];bs=cfg['training']['batch_size']
        if [r['epoch'] for r in curve]!=cfg['training']['epochs']:raise ValueError('checkpoint opportunity differs')
        for entry in curve:
            if entry['samples_seen']!=entry['epoch']*n or entry['step']!=entry['epoch']*math.ceil(n/bs):
                raise ValueError('exposure or optimizer accounting differs')
        chosen=earliest_minimum(curve)
        if (chosen['epoch'],chosen['step'])!=(trial['selected_epoch'],trial['selected_step']):raise ValueError('selected point differs')
        rows={'train':[r for r in all_rows['train'] if r['group_id'] in levels[trial['level']]],'dev':all_rows['dev']}
        cp=torch.load(root/trial['checkpoint_path'],map_location='cpu',weights_only=True)
        if (cp['schema']!='jungle-scale-checkpoint-v1' or cp['spec']!=cfg['spec']
                or cp['level']!=trial['level'] or cp['seed']!=trial['seed'] or cp['protocol_sha256']!=sha256_file(protocol)
                or cp['manifest_sha256']!=cfg['inputs']['manifest']['sha256']
                or cp['epoch']!=trial['selected_epoch'] or cp['step']!=trial['selected_step']):
            raise ValueError('scale checkpoint identity differs')
        restored=initialize('f1-h64',trial['seed']);restored.load_state_dict(cp['model'])
        if digest_state(restored)!=trial['selected_sha256']:raise ValueError('restored state differs')
        for split in ('train','dev'):
            with gzip.open(folder/(split+'-predictions.json.gz'),'rt') as stream:saved=json.load(stream)
            if saved['ids']!=[r['id'] for r in rows[split]]:raise ValueError('prediction membership differs')
            result=scores(rows[split],saved['probabilities'],decision_sets(rows[split],ds))
            if result!=trial[split]:raise ValueError('independent saved metric recomputation differs')
            if abs(chosen['metrics'][split]['teacher_kl']-result['metrics']['teacher_kl'])>1e-5:
                raise ValueError('chosen curve and selected predictions disagree')
            actual=numpy_probabilities(restored,tensors(rows[split],cfg['spec']['schema'])[0])
            maximum=max(maximum,float(np.abs(actual-np.asarray(saved['probabilities'])).max()));vectors+=len(actual)
    if maximum>1e-10:raise ValueError('restored independent prediction differs')
    result={'schema':'jungle-scale-training-verification-v1','passed':True,'trials':len(report['trials']),
        'prediction_vectors':vectors,'maximum_restore_difference':maximum,'epoch0_allowed':True,
        'result_sha256':sha256_file(output/'result.json'),'optimization_repeated':False}
    write_json(destination,result);return result
