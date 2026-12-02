"""One conditional CE+ranking development pilot; fixed C row exposure."""
from collections import defaultdict
import hashlib
import gzip
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data.development import sha256_file
from .data.standard_dataset import request, native_config
from .data.standard_training_inputs import load
from .data.supervision_study import committed_config, provenance
from .data.teacher_session import TeacherSession
from .decision_selection import evaluate, select
from .data.teacher_pv_prefix import audited_copy
from .inference import CPUModel
from .engine.teacher import write_json
from .engine.teacher_v2 import label
from .method_transfer import bindings, decision_sets
from .scale_training import epoch_batches
from .standard_training import initialize, export_core
from .supervision_training import digest_state
from .training import tensors, equal_group_weights, weighted_loss, export_model


def c_rows(root,cfg):
    manifest=json.loads((root/cfg['inputs']['manifest']['path']).read_text()); rows=load(root,manifest)
    levels=json.loads((root/cfg['inputs']['levels']['path']).read_text()); rows['train']=[r for r in rows['train'] if r['group_id'] in levels['C']]
    decisions=json.loads((root/cfg['inputs']['decisions']['path']).read_text())
    return rows,{s:decision_sets(rs,decisions) for s,rs in rows.items()}


def prepare_pairs(root,protocol):
    cfg=committed_config(root,protocol);bindings(root,cfg);output=root/cfg['output'];output.mkdir(parents=True,exist_ok=False)
    diagnosis=json.loads((root/cfg['inputs']['diagnosis']['path']).read_text())
    stability=json.loads((root/cfg['inputs']['stability']['path']).read_text())
    if not stability['passed'] or diagnosis['static_errors_in_teacher_subset']==0:
        raise ValueError('diagnostic conditions for ranking pilot absent')
    rows,ds=c_rows(root,cfg); by_id={r['id']:r for r in rows['train']}
    package=json.loads((root/cfg['inputs']['package']['path']).read_text()); candidates={c['id']:c for c in package['candidates']};episodes={e['id']:e for e in package['games']}
    selected=[]
    for profile in range(4):
        eligible=[d for d in ds['train'] if d['same_inventory'] and d['all_children_nonterminal'] and d['gap']>=.05 and d['episode_id'].startswith(f'fs1-p{profile}-')]
        used=set()
        for d in sorted(eligible,key=lambda x:x['parent_id']):
            if d['group_id'] in used:continue
            pairs=[(abs(d['parent_utilities'][i]-d['parent_utilities'][j]),i,j) for i in range(len(d['children'])) for j in range(i+1,len(d['children']))]
            gap,i,j=max(pairs,key=lambda x:(x[0],-x[1],-x[2]))
            selected.append({'parent_id':d['parent_id'],'group_id':d['group_id'],'profile':profile,
                             'children':[d['children'][i],d['children'][j]],'difference64':d['parent_utilities'][i]-d['parent_utilities'][j]})
            used.add(d['group_id'])
            if len(used)==cfg['pairs_per_profile']:break
        if len(used)!=cfg['pairs_per_profile']:raise ValueError('profile pair support insufficient')
    write_json(output/'selected-pairs.json',selected);start=time.perf_counter();deadline=start+cfg['teacher_seconds'];checked=[]
    with TeacherSession(root,native_config(root,cfg),output/'teacher',deadline) as native:
        for pair in selected:
            values=[]
            for identifier in pair['children']:
                candidate=candidates[identifier]
                if candidate['position']!=by_id[identifier]['position']:raise ValueError('pair endpoint differs from TRAIN row')
                req={**request(candidate,episodes[candidate['episode_id']],'root',32),'id':'rank32-'+identifier}
                try:response=native.ask(req,independent=True)
                except ValueError as error:
                    if str(error)!='immobile source requires immediate surrender':raise
                    response,_,_=audited_copy(req,json.loads((native.folder/'responses.jsonl').read_text().splitlines()[-1]))
                q=label(response);values.append(q[1]-q[0])
            delta=values[0]-values[1]
            checked.append({**pair,'difference32':delta,'retained':abs(delta)>=.05 and delta*pair['difference64']>0})
            write_json(output/'checked-pairs.json',checked)
            print('TRAIN stable pair',len(checked),'/',len(selected),flush=True)
    retained=[p for p in checked if p['retained']]
    report={**provenance(root,protocol),'selected':len(selected),'retained':len(retained),
            'passed':len(retained)>=cfg['minimum_stable_pairs'],'pairs':retained,'teacher_calls':2*len(selected),
            'elapsed_seconds':time.perf_counter()-start,'labels_replaced':False,'scope':'32 metadata-fixed TRAIN parent pairs; all original C CE labels unchanged'}
    write_json(output/'result.json',report);return report


def pair_loss(probabilities,first,second,signs,temperature):
    utility=probabilities[:,1]-probabilities[:,0]
    return F.softplus(-signs*(utility[first]-utility[second])/temperature).mean()


def comparison_gate(base,new,cfg):
    chosen=[(select(a,cfg['kl_allowance'])[1],select(b,cfg['kl_allowance'])[1]) for a,b in zip(base,new)]
    diffs=[b['dev']['same_inventory_decisions']['teacher_utility_regret']-a['dev']['same_inventory_decisions']['teacher_utility_regret'] for a,b in chosen]
    kl_diffs=[b['dev']['metrics']['teacher_kl']-a['dev']['metrics']['teacher_kl'] for a,b in chosen]
    all_groups=sorted(base[0][0]['dev']['metrics']['per_component']);rank_groups=sorted(base[0][0]['dev']['same_inventory_decisions']['per_component'])
    rank_indices=[all_groups.index(g) for g in rank_groups];rng=np.random.default_rng(cfg['bootstrap_seed'])
    samples=rng.integers(len(all_groups),size=(cfg['bootstrap_samples'],len(all_groups)));oob=[]
    for draw in samples:
        counts=np.bincount(draw,minlength=len(all_groups));rc=counts[rank_indices];omitted=np.flatnonzero(rc==0)
        if not rc.sum() or not len(omitted):continue
        held=[]
        for a,b in zip(base,new):
            values=[]
            for curve in (a,b):
                kl=np.asarray([[r['dev']['metrics']['per_component'][g]['teacher_kl'] for g in all_groups] for r in curve]);rd=np.asarray([[r['dev']['same_inventory_decisions']['per_component'][g]['teacher_utility_regret'] for g in rank_groups] for r in curve])
                kls=kl@counts/counts.sum();pp=int(kls.argmin());rs=rd@rc/rc.sum();eligible=np.flatnonzero(kls<=kls[pp]+cfg['kl_allowance'])
                minimum=min(rs[i] for i in eligible);rr=next(i for i in eligible if rs[i]<=minimum+1e-8);values.append(float(rd[rr,omitted].mean()))
            held.append(values[1]-values[0])
        oob.append(float(np.mean(held)))
    frequency=sum(x<0 for x in oob)/len(oob) if oob else 0.
    passed=np.mean(diffs)<=-cfg['minimum_regret_improvement'] and sum(x<0 for x in diffs)>=2 and max(kl_diffs)<=cfg['kl_allowance'] and frequency>=cfg['minimum_bootstrap_improvement_frequency']
    return {'passed':bool(passed),'mean_regret_difference':float(np.mean(diffs)),'seed_regret_differences':diffs,'seed_KL_differences':kl_diffs,
            'out_of_bag_improvement_frequency':frequency,'out_of_bag_valid_draws':len(oob),'out_of_bag_mean_difference':float(np.mean(oob)) if oob else None,
            'selection_bias_acknowledged':True}


def run(root,protocol):
    cfg=committed_config(root,protocol);bindings(root,cfg);output=root/cfg['output'];output.mkdir(parents=True,exist_ok=False)
    pairs=json.loads((root/cfg['inputs']['stable_pairs']['path']).read_text())
    if not pairs['passed']:raise ValueError('TRAIN sorting stability gate failed')
    rows,ds=c_rows(root,cfg);data={s:tensors(rs,cfg['spec']['schema']) for s,rs in rows.items()};by_id={r['id']:i for i,r in enumerate(rows['train'])}
    group_pairs=defaultdict(list)
    for p in pairs['pairs']:group_pairs[p['group_id']].append((by_id[p['children'][0]],by_id[p['children'][1]],1. if p['difference64']>0 else -1.))
    groups=sorted(group_pairs);weights=equal_group_weights(data['train'][2],[r['group_id'] for r in rows['train']])
    original=json.loads((root/cfg['inputs']['original_training']['path']).read_text());baseline=json.loads((root/cfg['inputs']['baseline']['path']).read_text())
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);start=time.perf_counter();deadline=start+cfg['limits']['seconds'];trials=[];curves=[];base_curves=[]
    for seed in cfg['seeds']:
        model=initialize('f1-h64',seed);initial=digest_state(model);optimizer=torch.optim.Adam(model.parameters(),lr=cfg['training']['learning_rate'])
        generator=torch.Generator().manual_seed(seed);pair_generator=torch.Generator().manual_seed(seed+900000);steps=seen=pair_exposures=0;order=hashlib.sha256();curve=[]
        folder=output/f'seed{seed}';folder.mkdir()
        def observe(epoch):
            if time.perf_counter()>deadline:raise TimeoutError('conditional rank training budget exceeded')
            model.eval();entry={'epoch':epoch,'step':steps,'samples_seen':seen,'pair_exposures':pair_exposures}
            with torch.no_grad():
                for split in ('train','dev'):
                    probabilities=model(*data[split][0]).softmax(1).numpy().astype(np.float64);entry[split]=evaluate(rows[split],probabilities,ds[split])
                    with gzip.open(folder/f'epoch{epoch}-{split}.json.gz','wt') as stream:
                        json.dump({'ids':[r['id'] for r in rows[split]],'probabilities':probabilities.tolist()},stream)
            path=folder/f'epoch{epoch}.pt';torch.save({'model':model.state_dict(),'epoch':epoch,'step':steps,'seed':seed,'protocol_sha256':sha256_file(protocol)},path)
            entry.update(checkpoint_path=path.relative_to(root).as_posix(),checkpoint_sha256=sha256_file(path),state_sha256=digest_state(model));curve.append(entry);write_json(folder/'curve.json',curve)
        observe(0);gradient_probe=None
        for epoch in range(1,max(cfg['training']['epochs'])+1):
            for indices in epoch_batches(len(rows['train']),cfg['training']['batch_size'],generator):
                model.train();optimizer.zero_grad(set_to_none=True)
                ce=weighted_loss(model(*(v[indices] for v in data['train'][0])),data['train'][1][indices],weights[indices],batch_mean=True)*(len(indices)/cfg['training']['batch_size'])
                group=groups[int(torch.randint(len(groups),(1,),generator=pair_generator))];selected=group_pairs[group]
                endpoints=sorted({i for a,b,_ in selected for i in (a,b)});mapping={v:i for i,v in enumerate(endpoints)}
                pp=model(*(v[endpoints] for v in data['train'][0])).softmax(1)
                rank=pair_loss(pp,[mapping[a] for a,b,s in selected],[mapping[b] for a,b,s in selected],torch.tensor([s for a,b,s in selected]),cfg['rank_temperature'])
                if gradient_probe is None:
                    cg=torch.autograd.grad(ce,tuple(model.parameters()),retain_graph=True);rg=torch.autograd.grad(cfg['rank_weight']*rank,tuple(model.parameters()),retain_graph=True)
                    cn=sum(float(x.square().sum()) for x in cg)**.5;rn=sum(float(x.square().sum()) for x in rg)**.5;dot=sum(float((a*b).sum()) for a,b in zip(cg,rg))
                    gradient_probe={'CE_norm':cn,'weighted_rank_norm':rn,'cosine':dot/(cn*rn) if cn*rn else None,'weight_changed_after_probe':False}
                loss=ce+cfg['rank_weight']*rank
                if not torch.isfinite(loss):raise ValueError('nonfinite auxiliary objective')
                loss.backward();optimizer.step();steps+=1;seen+=len(indices);pair_exposures+=len(selected);order.update(indices.numpy().tobytes())
            if epoch in cfg['training']['epochs']:observe(epoch)
        old=next(r for r in original['trials'] if r['level']=='C' and r['seed']==seed)
        if initial!=old['initial_sha256'] or order.hexdigest()!=old['order_sha256'] or steps!=old['optimization_steps_this_run'] or seen!=old['optimization_samples_this_run']:
            raise ValueError('CE exposure or initialization changed')
        p,r=select(curve,cfg['selection']['kl_allowance']);model.load_state_dict(torch.load(root/r['checkpoint_path'],map_location='cpu',weights_only=True)['model']);model.eval()
        condition='C-rank';path=folder/'model.json';export_model(path,export_core(model),{'condition':condition,'seed':seed,'step':r['step'],'protocol_sha256':sha256_file(protocol)})
        portable=CPUModel(json.loads(path.read_text()));export_error=0.
        for split in ('train','dev'):
            with gzip.open(folder/f"epoch{r['epoch']}-{split}.json.gz",'rt') as stream:saved=json.load(stream)
            export_error=max(export_error,float(np.max(np.abs(np.asarray([portable.predict(row) for row in rows[split]])-np.asarray(saved['probabilities'])))))
        if export_error>1e-5:raise ValueError('rank portable export differs')
        trial={'condition':condition,'seed':seed,'selected_epoch':r['epoch'],'selected_step':r['step'],'probability_epoch':p['epoch'],'export_error':export_error,
               'path':path.relative_to(root).as_posix(),'sha256':sha256_file(path),'checkpoint_path':r['checkpoint_path'],'checkpoint_sha256':r['checkpoint_sha256'],'protocol_sha256':sha256_file(protocol),
               'train':r['train'],'dev':r['dev'],'gradient_probe':gradient_probe,'steps':steps,'samples_seen':seen,'pair_exposures':pair_exposures,'CE_order_sha256':order.hexdigest()}
        write_json(folder/'result.json',trial);trials.append(trial);curves.append(curve)
        base_trial=next(t for t in baseline['trials'] if t['seed']==seed and t['condition']=='C-R');base_curves.append(json.loads(((root/base_trial['path']).parent/'curve.json').read_text()))
        print('rank pilot',seed,'epoch',r['epoch'],'devKL',r['dev']['metrics']['teacher_kl'],'regret',r['dev']['same_inventory_decisions']['teacher_utility_regret'],flush=True)
    gate=comparison_gate(base_curves,curves,cfg['selection']);report={**provenance(root,protocol),'trials':trials,'gate':gate,'stable_TRAIN_pairs':pairs['retained'],'C_labels_changed':False,'CE_exposure_matched':True,'confirmation_opened':False,'elapsed_seconds':time.perf_counter()-start}
    report['artifact_bytes']=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    if report['artifact_bytes']>cfg['limits']['artifact_bytes']:raise ValueError('rank artifacts exceed budget')
    write_json(output/'result.json',report);return report


def verify(root,protocol):
    cfg=committed_config(root,protocol);bindings(root,cfg);output=root/cfg['output']
    if (output/'verification.json').exists():raise ValueError('preserve verification')
    report=json.loads((output/'result.json').read_text());rows,ds=c_rows(root,cfg);curves=[];base=[];vectors=0
    for trial in report['trials']:
        folder=(root/trial['path']).parent;curve=json.loads((folder/'curve.json').read_text());curves.append(curve)
        baseline=json.loads((root/cfg['inputs']['baseline']['path']).read_text())
        old=next(t for t in baseline['trials'] if t['seed']==trial['seed'] and t['condition']=='C-R');base.append(json.loads(((root/old['path']).parent/'curve.json').read_text()))
        if [r['epoch'] for r in curve]!=cfg['training']['epochs']:raise ValueError('rank checkpoint inventory changed')
        for point in curve:
            if sha256_file(root/point['checkpoint_path'])!=point['checkpoint_sha256']:raise ValueError('rank checkpoint changed')
            for split in ('train','dev'):
                with gzip.open(folder/f"epoch{point['epoch']}-{split}.json.gz",'rt') as stream:saved=json.load(stream)
                if saved['ids']!=[r['id'] for r in rows[split]] or evaluate(rows[split],saved['probabilities'],ds[split])!=point[split]:
                    raise ValueError('rank saved curve differs')
                vectors+=len(rows[split])
        p,r=select(curve,cfg['selection']['kl_allowance'])
        if r['epoch']!=trial['selected_epoch'] or sha256_file(root/trial['path'])!=trial['sha256']:raise ValueError('rank selected point differs')
        cp=torch.load(root/trial['checkpoint_path'],map_location='cpu',weights_only=True);model=initialize('f1-h64',trial['seed']);model.load_state_dict(cp['model'])
        if digest_state(model)!=r['state_sha256']:raise ValueError('rank restored selected weights differ')
    if comparison_gate(base,curves,cfg['selection'])!=report['gate']:raise ValueError('rank gate differs')
    result={'passed':True,'saved_probability_vectors':vectors,'trials':len(report['trials']),'optimization_repeated':False,
            'result_sha256':sha256_file(output/'result.json')}
    write_json(output/'verification.json',result);return result
