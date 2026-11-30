"""Fixed paired NNUE/CNN experiment; only train and D are read."""
import gzip
import json
from pathlib import Path
import platform
import statistics
import shutil
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .data.development import sha256_file
from .data.paired_supervision import checked_json
from .data.supervision_study import committed_config, provenance, write_json
from .features import extract_features
from .paired_metrics import score
from .supervision_training import StudyNetwork, train_trial, numpy_probabilities as sparse_numpy, fit
from .training import tensors, read_split

CNN_SCHEMA='jungle-cnn22-c16-c16-h64-v1'
CHECKPOINT_SCHEMA='jungle-paired-value-checkpoint-v1'


class ValueCNN(nn.Module):
    def __init__(self,spec):
        super().__init__()
        if spec != {'input':'cnn','hidden':64,'schema':CNN_SCHEMA}: raise ValueError('fixed CNN specification required')
        self.spec=spec
        self.conv1=nn.Conv2d(22,16,3,padding=1)
        self.conv2=nn.Conv2d(16,16,3,padding=1)
        self.hidden=nn.Linear(1008+17,64)
        self.output=nn.Linear(64,3)

    def forward(self,board,context):
        if not self.training:
            # Preserve float32 training/state; avoid batched float32 inference
            # accumulation exceeding the independent float64 1e-5 gate.
            x=F.conv2d(board.double(),self.conv1.weight.double(),self.conv1.bias.double(),padding=1).clamp(0,1)
            x=F.conv2d(x,self.conv2.weight.double(),self.conv2.bias.double(),padding=1).clamp(0,1).flatten(1)
            hidden=F.linear(torch.cat((x,context.double()),1),self.hidden.weight.double(),self.hidden.bias.double()).clamp(0,1)
            return F.linear(hidden,self.output.weight.double(),self.output.bias.double())
        x=self.conv1(board).clamp(0,1)
        x=self.conv2(x).clamp(0,1).flatten(1)
        return self.output(self.hidden(torch.cat((x,context),1)).clamp(0,1))


def build_tensors(rows,schema):
    if schema!=CNN_SCHEMA: return tensors(rows,schema)
    board=np.zeros((len(rows),22,9,7),dtype=np.float32)
    board[:,16,:,:]=1
    board[:,17,8,3]=1; board[:,18,0,3]=1
    for x,y in ((3,7),(2,8),(4,8)): board[:,19,y,x]=1
    for x,y in ((3,1),(2,0),(4,0)): board[:,20,y,x]=1
    for y in (3,4,5):
        for x in (1,2,4,5): board[:,21,y,x]=1
    for i,r in enumerate(rows):
        extract_features(r)
        for square,piece in enumerate(r['board']):
            if piece: board[i,abs(piece)-1+(8 if piece<0 else 0),square//7,square%7]=1
    inputs=(torch.from_numpy(board),torch.tensor([r['common_globals'] for r in rows],dtype=torch.float32))
    return inputs,torch.tensor([r['target_wld'] for r in rows],dtype=torch.float32),torch.tensor([r['weight'] for r in rows],dtype=torch.float32)


def make_model(spec):
    return ValueCNN(spec) if spec['input']=='cnn' else StudyNetwork(spec)


def convolution(x,w,b):
    padded=np.pad(x,((0,0),(0,0),(1,1),(1,1)))
    view=np.lib.stride_tricks.sliding_window_view(padded,(3,3),axis=(2,3))
    n,c,y,z,_,_=view.shape
    # Explicit im2col cross-correlation, independent of Torch convolution.
    matrix=view.transpose(0,2,3,1,4,5).reshape(n*y*z,c*9)
    value=matrix@w.reshape(len(w),-1).T+b
    return value.reshape(n,y,z,len(w)).transpose(0,3,1,2)


def numpy_probabilities(model,inputs,batch_size=128):
    if model.spec['input']!='cnn': return sparse_numpy(model,inputs,batch_size)
    state={k:v.detach().numpy().astype(np.float64) for k,v in model.state_dict().items()}
    output=[]
    for i in range(0,len(inputs[0]),batch_size):
        x,ctx=[v[i:i+batch_size].numpy().astype(np.float64) for v in inputs]
        for layer in ('conv1','conv2'):
            x=np.clip(convolution(x,state[layer+'.weight'],state[layer+'.bias']),0,1)
        hidden=np.concatenate((x.reshape(len(x),-1),ctx),axis=1)@state['hidden.weight'].T+state['hidden.bias']
        logits=np.clip(hidden,0,1)@state['output.weight'].T+state['output.bias']
        p=np.exp(logits-logits.max(axis=1,keepdims=True)); output.append(p/p.sum(axis=1,keepdims=True))
    return np.concatenate(output)


def read_probabilities(path):
    with gzip.open(path,'rt') as stream: return json.load(stream)['probabilities']


def complete_inference_cost(model,spec,rows):
    sample=rows[:128]
    model.eval()
    with torch.no_grad():
        for r in sample[:2]: model(*build_tensors([r],spec['schema'])[0]).softmax(1)
        passes=[]
        for _ in range(3):
            tick=time.perf_counter()
            for r in sample: model(*build_tensors([r],spec['schema'])[0]).softmax(1)
            passes.append((time.perf_counter()-tick)/len(sample)*1e6)
    return {'microseconds_per_row_passes':passes,'median_microseconds':statistics.median(passes),
            'rows_per_pass':len(sample),'scope':'CPU2 Torch single-row input validation/build + forward + softmax; first128 D, excludes loading/IO; no incremental caching'}


def probe(rows,settings,limits):
    spec={'input':'cnn','hidden':64,'schema':CNN_SCHEMA}
    tick=time.perf_counter(); data=build_tensors(rows[:limits['probe_rows']],CNN_SCHEMA)
    preparation=time.perf_counter()-tick
    torch.manual_seed(1729); model=make_model(spec)
    p=model(*data[0]).softmax(1).detach().numpy()
    error=float(np.abs(p-numpy_probabilities(model,data[0])).max())
    if error>1e-5: raise ValueError('CNN independent initial forward disagreement')
    settings={**settings,'checkpoints':[0,limits['probe_updates']]}
    tick=time.perf_counter()
    fit(model,data,[r['group_id'] for r in rows[:limits['probe_rows']]],settings,1729,lambda step:None)
    elapsed=time.perf_counter()-tick
    estimate=elapsed/limits['probe_updates']*4096*6*limits['cnn_forecast_safety_factor']
    return {'updates':limits['probe_updates'],'rows':len(data[1]),'feature_preparation_seconds':preparation,
            'update_elapsed_seconds':elapsed,'six_cnn_updates_forecast_seconds_with_safety':estimate,
            'numpy_max_probability_error':error,'D_metrics_inspected':False,'e_opened':False,
            'fits_budget':estimate<limits['training_seconds']}


def run(root,protocol):
    config=committed_config(root,protocol)
    if config['experiment_id']!='paired-supervision-training-v1' or config['allowed_splits']!=['train','dev']:
        raise ValueError('unknown paired protocol')
    dataset=root/config['dataset']; manifest=checked_json(dataset/'manifest.json',config['dataset_manifest_sha256'])
    verification=checked_json(dataset/'verification.json',config['data_verification_sha256'])
    if not manifest['feasibility']['passed'] or not verification['passed']: raise ValueError('data gate failed')
    if config['reuse']['enabled']: raise ValueError('this bound dataset cannot reuse historical controls')
    rows={s:read_split(dataset/(s+'.jsonl'),manifest['splits'][s]) for s in ('train','dev')}
    output=root/config['output']; output.mkdir(parents=True,exist_ok=False)
    prov=provenance(root,protocol); prov['dataset_manifest_sha256']=config['dataset_manifest_sha256']
    write_json(output/'provenance.json',prov)
    torch.set_num_threads(config['training']['threads']); torch.use_deterministic_algorithms(True)
    tested=probe(rows['train'],config['training'],config['limits']); write_json(output/'cnn-probe.json',tested)
    print('CNN probe',tested,flush=True)
    if not tested['fits_budget']: raise ValueError('fixed CNN forecast exceeds authorized training budget')
    recovery=config.get('recovery')
    if recovery:
        previous_protocol=checked_json(root/recovery['original_protocol'],recovery['original_protocol_sha256'])
        for key in ('dataset_manifest_sha256','training','models','targets','seeds','confirmation'):
            if config[key]!=previous_protocol[key]: raise ValueError('recovery changed scientific condition')
    trials=[]; elapsed=tested['update_elapsed_seconds']+(recovery['original_elapsed_upper_seconds'] if recovery else 0)
    for item in config['models']:
        for target in config['targets']:
            for seed in config['seeds']:
                if elapsed>=config['limits']['training_seconds']: raise ValueError('aggregate training budget reached')
                folder=output/f'{item["id"]}-{target}-seed{seed}'
                if recovery and item['id']!='cnn-h64':
                    name=folder.name; original=root/recovery['original_run']/name
                    result=checked_json(original/'result.json',recovery['nnue_result_sha256'][name])
                    if (result['spec']!=item['spec'] or result['target']!=target or result['seed']!=seed):
                        raise ValueError('reused NNUE condition differs')
                    for file,record in result['artifacts'].items():
                        if sha256_file(original/file)!=record['sha256']: raise ValueError('reused NNUE asset changed')
                    shutil.copytree(original,folder)
                    result['execution_origin']={'reused':True,'source':original.relative_to(root).as_posix(),
                        'source_result_sha256':recovery['nnue_result_sha256'][name],
                        'git_head':recovery['original_git_head'],'reason':'CNN-only evaluation precision repair; NNUE code/inputs/updates/selection unchanged'}
                    write_json(folder/'result.json',result); trials.append(result)
                    print('reused verified NNUE',name,flush=True)
                    continue
                result=train_trial(rows,item['spec'],seed,config['training'],folder,prov,
                    model_factory=make_model,numpy_forward=numpy_probabilities,checkpoint_schema=CHECKPOINT_SCHEMA,
                    tensor_builder=build_tensors,optimization_target=target)
                if result['parameter_count']!=item['parameters']: raise ValueError('parameter specification mismatch')
                paired={s:score(rows[s],read_probabilities(folder/(s+'-selected.jsonl.gz')))[0] for s in rows}
                loaded=torch.load(folder/'selected.pt',map_location='cpu',weights_only=True)
                model=make_model(item['spec']); model.load_state_dict(loaded['state'])
                result['paired_metrics']=paired
                result['complete_inference_cost']=complete_inference_cost(model,item['spec'],rows['dev'])
                result.update(model_id=item['id'],target=target,directory=folder.name)
                elapsed+=result['elapsed_seconds']
                write_json(folder/'result.json',result); trials.append(result)
                print(item['id'],target,seed,'step',result['selected_step'],'D hard CE',round(paired['dev']['group']['hard_ce'],6),flush=True)
                write_json(output/'progress.json',{'completed_trials':len(trials),'elapsed_trial_seconds':elapsed})
    for seed in config['seeds']:
        if len({t['minibatch_order_sha256'] for t in trials if t['seed']==seed})!=1:
            raise ValueError('mini-batch order differs across conditions')
        for item in config['models']:
            if len({t['initial_state_sha256'] for t in trials if t['seed']==seed and t['model_id']==item['id']})!=1:
                raise ValueError('hard/soft initial weights differ')
    summaries=[]
    for item in config['models']:
        for target in config['targets']:
            chosen=[t for t in trials if (t['model_id'],t['target'])==(item['id'],target)]
            summaries.append({'condition':item['id']+'-'+target,'steps':[t['selected_step'] for t in chosen],
                'parameters':item['parameters'],'metrics':{s:{kind:{k:statistics.mean(t['paired_metrics'][s][kind][k] for t in chosen)
                for k in chosen[0]['paired_metrics'][s][kind]} for kind in ('group','row')} for s in rows},
                'elapsed_trial_seconds':sum(t['elapsed_seconds'] for t in chosen),
                'inference_median_microseconds':statistics.mean(t['complete_inference_cost']['median_microseconds'] for t in chosen)})
    allowed=[s for s in summaries if s['condition'].startswith(('f1-','shared-'))]
    selected=min(allowed,key=lambda s:(s['metrics']['dev']['group']['hard_ce'],s['condition']))['condition']
    result={'protocol':config,'provenance':prov,'trials':trials,'summaries':summaries,
            'D_selected_nnue_condition':selected,'cnn_probe':tested,'elapsed_trial_seconds_including_probe':elapsed,
            'e_opened':False,'old_test_opened':False,'new_trials':6 if recovery else len(trials),
            'condition_results':len(trials),
            'execution':{'final_conditions':len(trials),'original_optimization_attempts':30 if recovery else 0,
                         'reused_nnue_trials':24 if recovery else 0,'new_optimization_trials':6 if recovery else len(trials),
                         'elapsed_is_conservative_recovery_bound':bool(recovery)},
            'environment':{'python':platform.python_version(),'numpy':np.__version__,'torch':str(torch.__version__),
                'threads':torch.get_num_threads(),'device':'cpu','deterministic_algorithms':True}}
    write_json(output/'result.json',result); return result
