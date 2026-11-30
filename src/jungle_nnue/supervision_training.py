"""Fixed-step feature/data comparison and retrained input controls, dev only."""
import copy
import gzip
import hashlib
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch
from torch import nn

from .data.development import sha256_file
from .data.supervision_study import committed_config, provenance, write_json
from .features import FEATURE_SCHEMA, SHARED_FEATURE_SCHEMA
from .model import SparseNetwork
from .training import tensors, read_split, metrics, equal_group_weights, weighted_loss


class StudyNetwork(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        mode = spec['input']
        if mode not in ('full','board','context','presence','linear_context'):
            raise ValueError('unsupported study input')
        if mode == 'linear_context':
            self.linear = nn.Linear(17,3)
        else:
            self.core = SparseNetwork(spec['hidden'],spec['schema'])
            if mode == 'presence':
                self.core.pieces = nn.Embedding(16,spec['hidden'])
                nn.init.normal_(self.core.pieces.weight,mean=0,std=.02)
            if mode == 'context':
                self.core.pieces.weight.requires_grad_(False)
            if mode == 'board':
                self.core.context.weight.requires_grad_(False)

    def forward(self, ids, mask, context):
        mode=self.spec['input']
        if mode == 'linear_context':
            return self.linear(context)
        if mode == 'context':
            mask=torch.zeros_like(mask)
        elif mode == 'board':
            context=torch.zeros_like(context)
        elif mode == 'presence':
            ids=ids//63
        return self.core(ids,mask,context)


def numpy_probabilities(model, inputs, batch_size=512):
    """Independent float64 forward calculation, no Torch model evaluation."""
    state={k:v.detach().numpy().astype(np.float64) for k,v in model.state_dict().items()}
    mode=model.spec['input']
    result=[]
    for start in range(0,len(inputs[0]),batch_size):
        ids,mask,context=[v[start:start+batch_size].numpy().copy() for v in inputs]
        if mode=='linear_context':
            logits=context@state['linear.weight'].T+state['linear.bias']
        else:
            if mode=='presence': ids=ids//63
            if mode=='context': mask[:]=0
            if mode=='board': context[:]=0
            hidden=(state['core.pieces.weight'][ids]*mask[...,None]).sum(axis=1)
            hidden+=context@state['core.context.weight'].T+state['core.hidden_bias']
            logits=np.clip(hidden,0,1)@state['core.output.weight'].T+state['core.output.bias']
        p=np.exp(logits-logits.max(axis=1,keepdims=True))
        result.append(p/p.sum(axis=1,keepdims=True))
    return np.concatenate(result)


def digest_state(model):
    h=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(value.detach().numpy().tobytes())
    return h.hexdigest()


def evaluate(model,data,groups,batch_size):
    with torch.no_grad():
        model.eval()
        probabilities=torch.cat([model(*(v[i:i+batch_size] for v in data[0])).softmax(1)
                                 for i in range(0,len(data[1]),batch_size)])
    return metrics(probabilities,data[1],data[2],groups),probabilities


def fit(model,data,groups,settings,seed,observe):
    optimizer=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=settings['learning_rate'])
    weights=equal_group_weights(data[2],groups)
    shuffle=torch.Generator().manual_seed(seed)
    checkpoints=set(settings['checkpoints'])
    steps=0
    order_hash=hashlib.sha256()
    observe(0)
    while steps<max(checkpoints):
        order=torch.randperm(len(data[1]),generator=shuffle)
        for indices in order.split(settings['batch_size']):
            if steps==max(checkpoints): break
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss=weighted_loss(model(*(v[indices] for v in data[0])),data[1][indices],weights[indices],batch_mean=True)
            if not torch.isfinite(loss): raise ValueError('nonfinite loss')
            loss.backward()
            optimizer.step()
            steps+=1
            order_hash.update(indices.numpy().tobytes())
            if steps in checkpoints: observe(steps)
    return order_hash.hexdigest()


def train_trial(rows,spec,seed,settings,folder,run_provenance,*,
                model_factory=StudyNetwork,numpy_forward=numpy_probabilities,
                checkpoint_schema='jungle-supervision-study-checkpoint-v1',
                tensor_builder=tensors,optimization_target='hard'):
    folder.mkdir(parents=True)
    tick=time.perf_counter()
    data={s:tensor_builder(r,spec['schema']) for s,r in rows.items()}
    if optimization_target not in ('hard', 'soft'):
        raise ValueError('unsupported optimization target')
    fitting=data['train']
    if optimization_target == 'soft':
        soft=torch.tensor([r['search_wld'] for r in rows['train']],dtype=torch.float32)
        if (soft.shape != fitting[1].shape or not torch.isfinite(soft).all()
                or (soft < 0).any() or (soft > 1).any()
                or not torch.allclose(soft.sum(1),torch.ones(len(soft)),atol=1e-6,rtol=0)):
            raise ValueError('invalid soft optimization targets')
        fitting=(fitting[0],soft,fitting[2])
    groups={s:[r['group_id'] for r in rlist] for s,rlist in rows.items()}
    torch.manual_seed(seed)
    model=model_factory(spec)
    initial=digest_state(model)
    history=[]
    best=None
    with gzip.open(folder/'dev-curve.jsonl.gz','wt') as stream:
        def observe(step):
            nonlocal best
            entry={'step':step,'metrics':{}}
            for split in ('train','dev'):
                score,p=evaluate(model,data[split],groups[split],settings['evaluation_batch_size'])
                entry['metrics'][split]=score
                if split=='dev':
                    stream.write(json.dumps({'step':step,'probabilities':p.tolist()},separators=(',',':'))+'\n')
            value=entry['metrics']['dev']['equal_group_cross_entropy']
            if best is None or value<best['score']:
                best={'score':value,'step':step,'state':copy.deepcopy(model.state_dict())}
            history.append(entry)
        order_hash=fit(model,fitting,groups['train'],settings,seed,observe)
    model.load_state_dict(best['state'])
    checkpoint={'schema':checkpoint_schema,'spec':spec,'state':best['state'],
                'selected_step':best['step'],'provenance':run_provenance}
    torch.save(checkpoint,folder/'selected.pt')
    loaded=torch.load(folder/'selected.pt',map_location='cpu',weights_only=True)
    if loaded['schema']!=checkpoint_schema:
        raise ValueError('checkpoint schema mismatch')
    restored=model_factory(loaded['spec'])
    restored.load_state_dict(loaded['state'])
    final={}
    max_numpy_error=restore_error=0.0
    for split in ('train','dev'):
        score,p=evaluate(model,data[split],groups[split],settings['evaluation_batch_size'])
        again=evaluate(restored,data[split],groups[split],settings['evaluation_batch_size'])[1]
        restore_error=max(restore_error,float((p-again).abs().max()))
        reference=numpy_forward(model,data[split][0])
        max_numpy_error=max(max_numpy_error,float(np.abs(reference-p.numpy()).max()))
        final[split]=score
        with gzip.open(folder/(split+'-selected.jsonl.gz'),'wt') as stream:
            stream.write(json.dumps({'probabilities':p.tolist()},separators=(',',':'))+'\n')
    if restore_error!=0 or max_numpy_error>1e-5:
        raise ValueError('selected checkpoint/independent inference disagreement')
    result={'spec':spec,'seed':seed,'selected_step':best['step'],'history':history,'final_metrics':final,
            'parameter_count':sum(p.numel() for p in model.parameters()),
            'trainable_parameter_count':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'initial_state_sha256':initial,'minibatch_order_sha256':order_hash,
            'restored_max_probability_error':restore_error,'numpy_max_probability_error':max_numpy_error,
            'elapsed_seconds':time.perf_counter()-tick,
            'optimization_target':optimization_target,
            'artifacts':{p.name:{'bytes':p.stat().st_size,'sha256':sha256_file(p)} for p in folder.iterdir()}}
    write_json(folder/'result.json',result)
    return result


def run(root,protocol,dataset,output):
    config=committed_config(root,protocol)
    if config['experiment_id']!='data-supervision-hard-v1': raise ValueError('unknown protocol')
    if sha256_file(dataset/'manifest.json')!=config['dataset_manifest_sha256']:
        raise ValueError('prepared dataset identity changed')
    manifest=json.loads((dataset/'manifest.json').read_text())
    rows={s:read_split(dataset/(s+'.jsonl'),manifest['splits'][s]) for s in ('small','medium','dev')}
    output.mkdir(parents=True,exist_ok=False)
    run_provenance=provenance(root,protocol)
    run_provenance['dataset_manifest_sha256']=config['dataset_manifest_sha256']
    write_json(output/'provenance.json',run_provenance)
    torch.set_num_threads(config['training']['threads'])
    torch.use_deterministic_algorithms(True)
    baselines={}
    for level in ('small','medium'):
        weights=torch.tensor([r['weight'] for r in rows[level]],dtype=torch.float32)
        target=torch.tensor([r['target_wld'] for r in rows[level]],dtype=torch.float32)
        groups=[r['group_id'] for r in rows[level]]
        priors={}
        for name,w in (('row',weights),('group',equal_group_weights(weights,groups))):
            prior=(target*w[:,None]).sum(0)/w.sum()
            priors[name]={'wld':prior.tolist(),'dev':metrics(prior.expand(len(rows['dev']),-1),
                torch.tensor([r['target_wld'] for r in rows['dev']]),torch.tensor([r['weight'] for r in rows['dev']]),
                [r['group_id'] for r in rows['dev']])}
        baselines[level]=priors
    results=[]
    for item in config['models']:
        for level in item['levels']:
            for seed in config['seeds']:
                folder=output/f'{level}-{item["id"]}-seed{seed}'
                result=train_trial({'train':rows[level],'dev':rows['dev']},item['spec'],seed,config['training'],folder,run_provenance)
                result.update(model_id=item['id'],level=level,directory=folder.name)
                results.append(result)
                print(level,item['id'],seed,'step',result['selected_step'],'dev CE',round(result['final_metrics']['dev']['equal_group_cross_entropy'],6),flush=True)
    for seed in config['seeds']:
        for level in ('small','medium'):
            values={r['minibatch_order_sha256'] for r in results if r['seed']==seed and r['level']==level}
            if len(values)!=1: raise ValueError('models have different batch order')
        for item in config['models']:
            pair=[r for r in results if r['seed']==seed and r['model_id']==item['id']]
            if len(pair)==2 and pair[0]['initial_state_sha256']!=pair[1]['initial_state_sha256']:
                raise ValueError('cross-scale initialization differs')
    summaries=[]
    for item in config['models']:
        for level in item['levels']:
            selected=[r for r in results if r['model_id']==item['id'] and r['level']==level]
            summaries.append({'model_id':item['id'],'level':level,'steps':[r['selected_step'] for r in selected],
                'dev_group_ce':statistics.mean(r['final_metrics']['dev']['equal_group_cross_entropy'] for r in selected),
                'train_group_ce':statistics.mean(r['final_metrics']['train']['equal_group_cross_entropy'] for r in selected)})
    final={'protocol':config,'provenance':run_provenance,'baselines':baselines,'summaries':summaries,
           'trials':results,'test_files_opened':False,'elapsed_trial_seconds':sum(r['elapsed_seconds'] for r in results),
           'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform()}}
    write_json(output/'result.json',final)
    return final
