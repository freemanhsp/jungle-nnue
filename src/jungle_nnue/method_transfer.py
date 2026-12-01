"""Frozen-weight transfer diagnostics on strictly train/dev standard positions."""
import copy
import gzip
import json
import platform
import subprocess
import time
from collections import defaultdict

import numpy as np
import torch

from .data.development import sha256_file
from .data.standard_training_inputs import load
from .data.supervision_study import committed_config, provenance
from .engine.context import observation
from .engine.teacher import write_json
from .inference import CPUModel
from .standard_evaluation import teacher_scores, decision_scores
from .standard_training import initialize, export_core, SPECS
from .supervision_training import StudyNetwork, digest_state, fit, numpy_probabilities
from .training import tensors, export_model


def bindings(root, cfg):
    for item in cfg['inputs'].values():
        if sha256_file(root/item['path']) != item['sha256']:
            raise ValueError('bound transfer input changed: '+item['path'])


def source_model(root, item):
    path = root/item['path']
    if sha256_file(path) != item['sha256']:
        raise ValueError('source checkpoint changed')
    document = torch.load(path, map_location='cpu', weights_only=True)
    if (document['schema'] != 'jungle-paired-value-checkpoint-v1'
            or document['spec'] != SPECS['f1-h64']
            or document['selected_step'] != item['selected_step']):
        raise ValueError('source checkpoint contract differs')
    model = StudyNetwork(document['spec'])
    model.load_state_dict(document['state'], strict=True)
    return model


class Evaluator:
    def __init__(self, root, item):
        if sha256_file(root/item['path']) != item['sha256']:
            raise ValueError('portable transfer model changed')
        document=json.loads((root/item['path']).read_text())
        expected={'condition':item.get('model_condition',item['condition']),'seed':item['seed'],
                  'step':item['selected_step'],'protocol_sha256':item['protocol_sha256']}
        if document['provenance']!=expected: raise ValueError('portable identity differs')
        self.model = CPUModel(document)

    def __call__(self, position):
        w, l, _ = self.model.predict(observation(position, check_terminal=False))
        return w-l


def decision_sets(rows, decisions):
    by_id = {r['id']: r for r in rows}
    result = []
    for d in decisions:
        if not all(i in by_id for i in d['children']):
            continue
        inventories = {tuple(sorted(x for x in by_id[i]['position']['board'] if x)) for i in d['children']}
        result.append({**d, 'same_inventory':len(inventories)==1})
    return result


def scores(rows, p, decisions):
    p = np.asarray(p,dtype=np.float64).tolist()
    return {'metrics':teacher_scores(rows, p),
            'decisions':decision_scores(rows, p, decisions),
            'same_inventory_decisions':decision_scores(rows, p, [d for d in decisions if d['same_inventory']])}


def summarize(trials):
    names = sorted({r['condition'] for r in trials})
    result = {}
    for name in names:
        rs = [r for r in trials if r['condition']==name]
        result[name] = {'seeds':[r['seed'] for r in rs], 'steps':[r['selected_step'] for r in rs]}
        for split in ('train','dev'):
            result[name][split] = {k:float(np.mean([r[split]['metrics'][k] for r in rs]))
                                  for k in ('teacher_kl','teacher_cross_entropy','teacher_entropy','utility_mse')}
        result[name]['dev_same_inventory'] = {k:float(np.mean([r['dev']['same_inventory_decisions'][k] for r in rs]))
                 for k in ('teacher_utility_regret','top_choice_accuracy')
                 if all(k in r['dev']['same_inventory_decisions'] for r in rs)}
    return result


def run(root, protocol):
    cfg = committed_config(root, protocol); bindings(root,cfg)
    if not set(cfg['conditions']) <= {'source','reuse-scratch','scratch-f1','scratch-presence','transfer','transfer-low','transfer-trunk','scratch-trunk'}:
        raise ValueError('unknown transfer condition')
    if 'audit' in cfg['inputs'] and not json.loads((root/cfg['inputs']['audit']['path']).read_text())['ready_for_training']:
        raise ValueError('independent dataset support gate failed')
    manifest = json.loads((root/cfg['inputs']['manifest']['path']).read_text())
    rows = load(root,manifest)
    if cfg.get('training_episode_ids'):
        selected = set(cfg['training_episode_ids'])
        if not selected <= {r['episode_id'] for r in rows['train']}:
            raise ValueError('unknown training episode subset')
        rows['train'] = [r for r in rows['train'] if r['episode_id'] in selected]
    ds = json.loads((root/cfg['inputs']['decisions']['path']).read_text())
    decisions = {s:decision_sets(rs,ds) for s,rs in rows.items()}
    output = root/cfg['output']; output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter(); deadline=started+cfg['limits']['seconds']
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    trials=[]
    for seed in cfg['seeds']:
        for condition in cfg['conditions']:
            folder=output/(condition+f'-seed{seed}'); folder.mkdir()
            if condition in ('source','transfer','transfer-low','transfer-trunk'):
                model=source_model(root,cfg['inputs']['source'+str(seed)])
            else:
                model=initialize('presence-h64' if condition=='scratch-presence' else 'f1-h64',seed)
            if condition in ('transfer-trunk','scratch-trunk'): model.core.pieces.weight.requires_grad_(False)
            initial=digest_state(model); spec=model.spec
            data={s:tensors(rs,spec['schema']) for s,rs in rows.items()}
            curve=[]; best=None; settings=dict(cfg['training'])
            if condition=='transfer-low': settings['learning_rate']=cfg['low_learning_rate']
            if condition=='source': settings['checkpoints']=[0]
            reused=condition=='reuse-scratch'
            def observe(step):
                nonlocal best
                if time.perf_counter()>deadline: raise ValueError('transfer wall budget exceeded')
                entry={'step':step,'metrics':{}}
                with torch.no_grad():
                    model.eval()
                    for split in ('train','dev'):
                        p=model(*data[split][0]).softmax(1).numpy()
                        entry['metrics'][split]=teacher_scores(rows[split],p.astype(np.float64).tolist())
                curve.append(entry)
                value=entry['metrics']['dev']['teacher_kl']
                if best is None or value<best['metric']:
                    best={'step':step,'metric':value,'state':copy.deepcopy(model.state_dict())}
                write_json(folder/'curve.json',curve)
            if reused:
                if cfg.get('training_episode_ids'): raise ValueError('historical baseline cannot be reused on a subset')
                recipe=json.loads((root/cfg['inputs']['baseline_protocol']['path']).read_text())
                if recipe['training']!=settings: raise ValueError('historical training recipe differs')
                cp=torch.load(root/cfg['inputs']['baseline'+str(seed)]['path'],map_location='cpu',weights_only=True)
                if cp['schema']!='jungle-standard-teacher-checkpoint-v1' or cp['spec']!=spec or cp['seed']!=seed or cp['manifest_sha256']!=cfg['inputs']['manifest']['sha256']:
                    raise ValueError('reused baseline differs')
                baseline=json.loads((root/cfg['inputs']['baseline_result'+str(seed)]['path']).read_text())
                if baseline['selected_step']!=cp['step']: raise ValueError('historical selected step differs')
                if initial!=baseline['initial_sha256']: raise ValueError('baseline initialization differs')
                model.load_state_dict(cp['model'],strict=True); observe(cp['step'])
                order=baseline['order_sha256']
            else:
                order=fit(model,data['train'],[r['group_id'] for r in rows['train']],settings,seed,observe)
                model.load_state_dict(best['state'])
            model.eval(); selected=digest_state(model)
            results={}; max_error=0.
            for split in ('train','dev'):
                p=numpy_probabilities(model,data[split][0])
                with torch.no_grad(): actual=model(*data[split][0]).softmax(1).numpy()
                max_error=max(max_error,float(np.abs(p-actual).max()))
                results[split]=scores(rows[split],p,decisions[split])
                with gzip.open(folder/(split+'-predictions.json.gz'),'wt') as stream:
                    json.dump({'ids':[r['id'] for r in rows[split]],'probabilities':p.tolist()},stream)
            if max_error>1e-5: raise ValueError('transfer independent forward differs')
            torch.save({'schema':'jungle-standard-teacher-checkpoint-v1','spec':spec,'seed':seed,'step':best['step'],
                        'model':model.state_dict(),'manifest_sha256':cfg['inputs']['manifest']['sha256']},folder/'selected.pt')
            export_model(folder/'model.json',export_core(model),{'protocol_sha256':sha256_file(protocol),
                         'condition':condition,'seed':seed,'step':best['step']})
            portable=CPUModel(json.loads((folder/'model.json').read_text()))
            exported=np.asarray([portable.predict(r) for r in rows['dev'][:8]])
            error=float(np.abs(exported-numpy_probabilities(model,data['dev'][0])[:8]).max())
            if error>1e-5: raise ValueError('transfer export differs')
            result={'condition':condition,'seed':seed,'selected_step':best['step'],**results,'initial_sha256':initial,
                    'selected_sha256':selected,'order_sha256':order,'independent_forward_error':max_error,'export_error':error,
                    'optimizer':'fresh Adam' if not reused and condition!='source' else 'none in this run',
                    'optimization_steps_this_run':0 if reused else max(settings['checkpoints']),
                    'learning_rate':None if condition=='source' or reused else settings['learning_rate'],
                    'reused_historical_training':reused,'path':(folder/'model.json').relative_to(root).as_posix(),
                    'sha256':sha256_file(folder/'model.json'),'checkpoint_path':(folder/'selected.pt').relative_to(root).as_posix(),
                    'checkpoint_sha256':sha256_file(folder/'selected.pt')}
            result['parameters']=sum(p.numel() for p in model.parameters())
            result['trainable_parameters']=sum(p.numel() for p in model.parameters() if p.requires_grad)
            result['protocol_sha256']=sha256_file(protocol)
            steps=result['optimization_steps_this_run'];n=len(rows['train']);batch_size=settings['batch_size']
            batches=(n+batch_size-1)//batch_size
            result['optimization_samples_this_run']=(steps//batches)*n+sum(min(batch_size,n-i*batch_size) for i in range(steps%batches))
            result['files_sha256']={p.name:sha256_file(p) for p in folder.iterdir() if p.is_file()}
            write_json(folder/'result.json',result); trials.append(result)
            print(condition,seed,'step',best['step'],'devKL',round(result['dev']['metrics']['teacher_kl'],6),flush=True)
    for seed in cfg['seeds']:
        fresh=[r for r in trials if r['seed']==seed and r['optimization_steps_this_run']>0]
        paired=[r for r in trials if r['seed']==seed and r['condition']!='source']
        if len({r['order_sha256'] for r in paired})>1: raise ValueError('paired batches differ')
        a=[r for r in trials if r['seed']==seed and r['condition']=='source']
        if a and any(r['initial_sha256']!=a[0]['selected_sha256'] for r in fresh if r['condition'].startswith('transfer')):
            raise ValueError('pretrained initial state differs')
    prior=np.average([r['target_wld'] for r in rows['train']],axis=0,weights=[r['weight'] for r in rows['train']])
    baselines={n:scores(rows['dev'],[p]*len(rows['dev']),decisions['dev']) for n,p in [('uniform',[1/3]*3),('train-prior',prior.tolist())]}
    report={'schema':'jungle-method-transfer-result-v1',**provenance(root,protocol),'trials':trials,'summary':summarize(trials),
            'baselines':baselines,'rows':{s:len(v) for s,v in rows.items()},
            'components':{s:len({r['group_id'] for r in v}) for s,v in rows.items()},
            'optimization_steps':sum(r['optimization_steps_this_run'] for r in trials),
            'confirmation_opened':False,'elapsed_seconds':time.perf_counter()-started,
            'environment':{'torch':torch.__version__,'platform':platform.platform()}}
    report['artifact_bytes']=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    if report['artifact_bytes']>cfg['limits']['artifact_bytes']: raise ValueError('transfer storage exceeded')
    write_json(output/'result.json',report); bindings(root,cfg); return report
