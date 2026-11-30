"""Proposed fixed-budget teacher training entry; preparation never invokes run."""
import copy
import gzip
import json
import time
from collections import defaultdict
import numpy as np
import torch
from .data.development import sha256_file
from .data.standard_training_inputs import load
from .data.supervision_study import committed_config
from .features import FEATURE_SCHEMA, SHARED_FEATURE_SCHEMA
from .supervision_training import StudyNetwork, fit, digest_state, numpy_probabilities
from .training import tensors, export_model
from .engine.teacher import write_json

SPECS={'presence-h64':{'input':'presence','hidden':64,'schema':FEATURE_SCHEMA},
       'f1-h64':{'input':'full','hidden':64,'schema':FEATURE_SCHEMA},
       'shared-h64':{'input':'full','hidden':64,'schema':SHARED_FEATURE_SCHEMA},
       'capacity-f1-h72':{'input':'full','hidden':72,'schema':FEATURE_SCHEMA}}


def initialize(name,seed):
    spec=SPECS[name]; width=spec['hidden']; torch.manual_seed(seed)
    reference=StudyNetwork({'input':'full','hidden':width,'schema':FEATURE_SCHEMA})
    piece_base=reference.core.pieces.weight.detach()[::63].clone()
    torch.manual_seed(seed); model=StudyNetwork(spec)
    with torch.no_grad():
        model.core.context.weight.copy_(reference.core.context.weight)
        model.core.hidden_bias.copy_(reference.core.hidden_bias)
        model.core.output.load_state_dict(reference.core.output.state_dict())
        if spec['input']=='presence': model.core.pieces.weight.copy_(piece_base)
        else:
            model.core.pieces.weight.zero_()
            model.core.pieces.weight[:1008].copy_(piece_base.repeat_interleave(63,dim=0))
    return model


def export_core(model):
    core=copy.deepcopy(model.core)
    if model.spec['input']=='presence':
        core.pieces=torch.nn.Embedding(1008,model.spec['hidden'])
        with torch.no_grad(): core.pieces.weight.copy_(model.core.pieces.weight.repeat_interleave(63,dim=0))
    return core


def score_teacher(rows,probabilities):
    target=np.asarray([r['target_wld'] for r in rows],dtype=np.float64)
    p=np.asarray(probabilities,dtype=np.float64)
    if p.shape!=target.shape or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-6,rtol=0):
        raise ValueError('invalid model probabilities')
    ce=-(target*np.log(np.maximum(p,1e-12))).sum(1)
    entropy=-(target*np.log(np.maximum(target,1e-12))).sum(1)
    utility=((p[:,0]-p[:,1])-(target[:,0]-target[:,1]))**2
    groups=defaultdict(list)
    for i,r in enumerate(rows): groups[r['group_id']].append(i)
    def weighted(values):
        return float(np.mean([np.average(values[indices],weights=[rows[i]['weight'] for i in indices]) for indices in groups.values()]))
    result={'teacher_cross_entropy':weighted(ce),'teacher_entropy':weighted(entropy),
            'teacher_kl':weighted(ce-entropy),'utility_mse':weighted(utility),'components':len(groups),'rows':len(rows)}
    return result


def score_decisions(rows,probabilities,decisions):
    by_id={r['id']:(r,p) for r,p in zip(rows,probabilities)}; grouped=defaultdict(list)
    for d in decisions:
        if not d['all_children_nonterminal'] or d['gap']<.05 or not all(i in by_id for i in d['children']): continue
        prediction=[by_id[i][1][1]-by_id[i][1][0] for i in d['children']]
        tied=[i for i,p in enumerate(prediction) if max(prediction)-p<=1e-8]
        truth=d['parent_utilities']; regret=max(truth)-float(np.mean([truth[i] for i in tied]))
        success=float(np.mean([max(truth)-truth[i]<=.01 for i in tied]))
        grouped[d['group_id']].append((regret,success,float(len(tied)>1)))
    means=[np.mean(v,axis=0) for v in grouped.values()]
    if not means: return {'decision_groups':0,'components':0}
    score=np.mean(means,axis=0)
    return {'decision_groups':sum(len(v) for v in grouped.values()),'components':len(means),
            'teacher_utility_regret':float(score[0]),'top_choice_accuracy':float(score[1]),'prediction_tie_fraction':float(score[2]),
            'tie_policy':'average teacher utility and success across predicted ties; no arbitrary favorable tie break'}


def run(root,protocol):
    cfg=committed_config(root,protocol)
    for item in cfg['inputs'].values():
        if sha256_file(root/item['path'])!=item['sha256']: raise ValueError('frozen training input changed')
    manifest=json.loads((root/cfg['inputs']['manifest']['path']).read_text())
    audit=json.loads((root/cfg['inputs']['audit']['path']).read_text())
    if not audit['ready_for_user_review']: raise ValueError('preparation gates failed')
    rows=load(root,manifest); torch.set_num_threads(2); output=root/cfg['output']; output.mkdir(parents=True)
    decisions=json.loads((root/cfg['inputs']['decisions']['path']).read_text())
    deadline=time.perf_counter()+cfg['limits']['seconds']; results=[]
    for seed in cfg['seeds']:
        for name in cfg['conditions']:
            folder=output/(name+f'-seed{seed}'); folder.mkdir()
            model=initialize(name,seed); spec=SPECS[name]; initial=digest_state(model)
            data={s:tensors(v,spec['schema']) for s,v in rows.items()}; groups=[r['group_id'] for r in rows['train']]
            curve=[]; best=None
            def observe(step):
                nonlocal best
                if time.perf_counter()>deadline: raise ValueError('training wall time budget exceeded')
                entry={'step':step,'metrics':{}}
                with torch.no_grad():
                    model.eval()
                    for split in ('train','dev'):
                        p=model(*data[split][0]).softmax(1).numpy()
                        entry['metrics'][split]=score_teacher(rows[split],p)
                curve.append(entry)
                if best is None or entry['metrics']['dev']['teacher_kl']<best['metric']:
                    best={'step':step,'metric':entry['metrics']['dev']['teacher_kl'],
                          'state':copy.deepcopy(model.state_dict())}
                write_json(folder/'curve.json',curve)
            order=fit(model,data['train'],groups,cfg['training'],seed,observe)
            model.load_state_dict(best['state']); model.eval()
            with torch.no_grad(): p=model(*data['dev'][0]).softmax(1).numpy()
            independent=numpy_probabilities(model,data['dev'][0])
            delta=float(np.abs(p-independent).max())
            if delta>1e-5: raise ValueError('selected independent forward mismatch')
            torch.save({'schema':'jungle-standard-teacher-checkpoint-v1','spec':spec,'seed':seed,'step':best['step'],
                        'model':model.state_dict(),'manifest_sha256':sha256_file(root/cfg['inputs']['manifest']['path'])},folder/'selected.pt')
            core=export_core(model)
            export_model(folder/'model.json',core,{'protocol_sha256':sha256_file(protocol),'condition':name,'seed':seed,'step':best['step']})
            with gzip.open(folder/'dev-predictions.json.gz','wt') as stream: json.dump({'ids':[r['id'] for r in rows['dev']],
                                                                                       'probabilities':independent.tolist()},stream)
            result={'condition':name,'seed':seed,'selected_step':best['step'],'dev':score_teacher(rows['dev'],independent),
                    'dev_decisions':score_decisions(rows['dev'],independent,decisions),
                    'parameters':sum(v.numel() for v in model.parameters()),'initial_sha256':initial,
                    'order_sha256':order,'independent_forward_max_error':delta,
                    'files_sha256':{p.name:sha256_file(p) for p in folder.iterdir() if p.is_file()}}
            write_json(folder/'result.json',result); results.append(result)
            if sum(p.stat().st_size for p in output.rglob('*') if p.is_file())>cfg['limits']['artifact_bytes']:
                raise ValueError('training storage budget exceeded')
    report={'results':results,'confirmation_opened':False,'protocol_sha256':sha256_file(protocol)}
    write_json(output/'result.json',report); return report
