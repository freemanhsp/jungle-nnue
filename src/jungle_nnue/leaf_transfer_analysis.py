"""Saved-result consolidation and independent two-ply confirmation diagnostics."""
import gzip
import json
import math
import time
import numpy as np

from .data.development import sha256_file
from .data.supervision_study import committed_config, provenance, group_mass
from .engine.decision_verification import TerminalProof
from .engine.teacher import write_json
from .leaf_transfer_confirmation import score


def tactical_errors(rows, p, proofs):
    result={}
    for name, kind in (('all',None),('O','O'),('L','L')):
        ids=[i for i,r in enumerate(rows) if proofs[i]['winner'] is not None and (kind is None or r['arm']==kind)]
        classes=[0 if proofs[i]['winner']==rows[i]['position']['side'] else 1 for i in ids]
        wrong=[i for i,k in zip(ids,classes) if p[i,k]<=p[i,1-k]]
        result[name]={'proved_nonterminal_rows':len(ids),'components':len({rows[i]['group_id'] for i in ids}),
            'wrong_or_tied_utility':len(wrong),'wrong_opposite_probability_at_least_0_9':int(sum(max(p[i,:2])>=.9 for i in wrong)),
            'mean_probability_on_proved_class':float(np.mean([p[i,k] for i,k in zip(ids,classes)])) if ids else None}
    return result


def mean_trials(trials):
    out={}
    for name in sorted({t['condition'] for t in trials}):
        ts=[t for t in trials if t['condition']==name]
        out[name]={'seeds':[t['seed'] for t in ts], 'selected_epochs':[t['selected_epoch'] for t in ts]}
        for section in ('metrics','decisions','same_inventory_decisions'):
            keys=('teacher_kl','teacher_cross_entropy','utility_mse') if section=='metrics' else ('teacher_utility_regret','top_choice_accuracy','decision_groups','components')
            out[name][section]={k:float(np.mean([t[section][k] for t in ts])) for k in keys if all(k in t[section] for t in ts)}
        out[name]['strata']={a:{k:float(np.mean([t['strata'][a][k] for t in ts])) for k in ('teacher_kl','utility_mse')} for a in ('O','L')}
    return out


def render_curves(path, curves):
    payload=json.dumps(curves,ensure_ascii=False).replace('</',r'<\/')
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>0028 学习曲线</title>
<style>body{font:16px system-ui;max-width:1100px;margin:30px auto;padding:0 20px;color:#17212b;background:#fafafa}select{font:inherit;margin:5px;padding:7px}svg{width:100%;background:white;border:1px solid #ccd}#legend{line-height:2}text{font:13px system-ui}label{margin-right:20px}</style>
<h1>0028：固定采样与完整关系对照</h1><p>实验日期：2026-12-03。KL 单位为 nat，越小越接近教师；曲线为三个训练种子的均值。epoch 0 是未优化初始化，横轴为完整训练轮数。每组均跑到64轮，导出点由共同开发集最早严格最小值选择；确认集只评价冻结权重。</p>
<label>阶段 <select id="phase"><option value="sampling">F1 普通／搜索叶子采样</option><option value="features">P／PT／近参数容量</option></select></label>
<label>指标 <select id="metric"><option value="teacher_kl">全范围 KL</option><option value="leaf_kl">搜索叶子 KL</option><option value="ordinary_kl">普通局面 KL</option><option value="regret">同子力高差 regret</option></select></label>
<label><input type="checkbox" id="log" checked>压缩 epoch 横轴</label><div id="legend"></div><svg id="chart" viewBox="0 0 1000 540"></svg><p id="description"></p>
<script>const curves=DATA;const colors=['#1769aa','#b72e40','#27874b'];const svg=document.querySelector('#chart');
function node(tag,attributes,text){let e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(let k in attributes)e.setAttribute(k,attributes[k]);if(text!==undefined)e.textContent=text;svg.append(e);return e}
function draw(){svg.innerHTML='';let phase=document.querySelector('#phase').value,key=document.querySelector('#metric').value,log=document.querySelector('#log').checked;let names=Object.keys(curves).filter(n=>phase==='sampling'?n.startsWith('sampling-'):!n.startsWith('sampling-'));let sets=names.flatMap((n,i)=>['train','dev'].map(s=>({name:n,split:s,color:colors[i],points:curves[n].map(r=>[r.epoch,r[s][key]])}))).filter(s=>s.points.some(p=>p[1]!==null));let all=sets.flatMap(s=>s.points.filter(p=>p[1]!==null));let ymax=Math.max(.01,...all.map(p=>p[1]))*1.08;let X=x=>70+870*(log?Math.log1p(x)/Math.log(65):x/64),Y=y=>460-390*y/ymax;
node('line',{x1:70,y1:460,x2:950,y2:460,stroke:'#456'});node('line',{x1:70,y1:70,x2:70,y2:460,stroke:'#456'});
for(let i=0;i<=5;i++){let v=ymax*i/5;node('line',{x1:70,y1:Y(v),x2:950,y2:Y(v),stroke:'#eef'});node('text',{x:62,y:Y(v)+4,'text-anchor':'end'},v.toFixed(3))}for(let e of [0,1,2,4,8,16,32,64])node('text',{x:X(e),y:484,'text-anchor':'middle'},e);node('text',{x:510,y:520,'text-anchor':'middle'},'完整 epoch');
for(let s of sets){let points=s.points.filter(p=>p[1]!==null);node('polyline',{points:points.map(p=>X(p[0])+','+Y(p[1])).join(' '),fill:'none',stroke:s.color,'stroke-width':2,'stroke-dasharray':s.split==='train'?'6 4':''});for(let p of points){let c=node('circle',{cx:X(p[0]),cy:Y(p[1]),r:3,fill:s.color});let t=document.createElementNS('http://www.w3.org/2000/svg','title');t.textContent=s.name+' '+s.split+' epoch '+p[0]+': '+p[1].toFixed(6);c.append(t)}}
document.querySelector('#legend').textContent=names.join(' ／ ')+'；实线 dev，虚线 TRAIN。悬停数据点查看数值。';document.querySelector('#description').textContent=key==='regret'?'regret 为教师最优候选与模型所选候选的 W−L 效用差；只包含两子局面均非终局、同子力、教师间隔至少0.05的预定候选组。':'KL 描述教师概率拟合，曲线下降不能单独证明走法或实际棋力改善。';}
for(let id of ['phase','metric','log'])document.querySelector('#'+id).addEventListener('change',draw);draw();</script></html>'''
    path.write_text(html.replace('DATA',payload))


def run(root,protocol):
    cfg=committed_config(root,protocol)
    for item in cfg['inputs'].values():
        if sha256_file(root/item['path'])!=item['sha256']:raise ValueError('analysis input changed: '+item['path'])
    read=lambda name:json.loads((root/cfg['inputs'][name]['path']).read_text())
    sampling,features,confirmation,matches=map(read,('sampling','features','confirmation','matches'))
    for result_name,verify_name in (('sampling','sampling_verification'),('features','features_verification'),('confirmation','confirmation_verification'),('matches','matches_verification')):
        v=read(verify_name)
        if v.get('passed') is not True or v['result_sha256']!=cfg['inputs'][result_name]['sha256']:raise ValueError('independent verification missing: '+result_name)
    out=root/cfg['output'];out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();deadline=start+cfg['limits']['seconds']
    row_binding=confirmation['rows_binding']; row_path=root/row_binding['path']
    if sha256_file(row_path)!=row_binding['sha256'] or row_path.stat().st_size!=row_binding['bytes']:
        raise ValueError('independently verified confirmation row binding changed')
    rows=[json.loads(line) for line in row_path.read_text().splitlines()]
    if len(rows)!=row_binding['rows']:raise ValueError('confirmation row count changed')
    manifest=read('manifest');train_split=cfg['train_split']
    if train_split not in ('O','L'):raise ValueError('descriptive prior must use the frozen feature TRAIN arm')
    train_binding=manifest['splits'][train_split];train_path=root/train_binding['path']
    if any(t['train_split']!=train_split or t['train_sha256']!=train_binding['sha256'] for t in features['trials']):
        raise ValueError('descriptive prior differs from the frozen feature training data')
    if sha256_file(train_path)!=train_binding['sha256'] or train_path.stat().st_size!=train_binding['bytes']:
        raise ValueError('TRAIN prior input binding changed')
    training=[json.loads(line) for line in train_path.read_text().splitlines()]
    if len(training)!=train_binding['rows']:raise ValueError('TRAIN prior row count changed')
    mass=group_mass(training)
    prior=[sum(w*r['target_wld'][k] for w,r in zip(mass,training)) for k in range(3)]
    decision_path=row_path.parent/'decisions.json'
    if sha256_file(decision_path)!=confirmation['files_sha256']['decisions.json']:
        raise ValueError('verified confirmation decision binding changed')
    decisions=json.loads(decision_path.read_text())
    baselines={}
    for name,values in (('uniform',[1/3]*3),('frozen_TRAIN_component_prior',prior)):
        p=np.asarray([r['target_wld'] if r['terminal'] else values for r in rows])
        baselines[name]={'probabilities':values,**score(rows,p,decisions)}
    proof=TerminalProof(deadline);proved=[]
    for row in rows:
        if row['terminal']:proved.append({'id':row['id'],'winner':None,'terminal':True});continue
        p=row['position'];win=proof.can_force(p,p['side'],2);loss=proof.can_force(p,-p['side'],2)
        if win and loss:raise ValueError('inconsistent independent win and loss proofs')
        proved.append({'id':row['id'],'winner':p['side'] if win else -p['side'] if loss else None,'terminal':False})
    teacher=np.asarray([r['target_wld'] for r in rows]);modal_errors=[]
    for i,p in enumerate(proved):
        if p['winner'] is not None:
            k=0 if p['winner']==rows[i]['position']['side'] else 1
            if not teacher[i,k]>max(teacher[i,j] for j in range(3) if j!=k):modal_errors.append({'id':rows[i]['id'],'arm':rows[i]['arm'],'proved_class':k,'teacher_wld':teacher[i].tolist()})
    tactical={}
    for trial in confirmation['trials']:
        with gzip.open(root/trial['predictions']['path'],'rt') as f:saved=json.load(f)
        if sha256_file(root/trial['predictions']['path'])!=trial['predictions']['sha256'] or saved['ids']!=[r['id'] for r in rows]:raise ValueError('analysis saved prediction changed')
        tactical[trial['condition']+'-seed'+str(trial['seed'])]=tactical_errors(rows,np.asarray(saved['probabilities']),proved)
    curves={}
    for trial in [*sampling['trials'],*features['trials']]:
        folder=(root/trial['path']).parent;curve=json.loads((folder/'curve.json').read_text())
        if sha256_file(folder/'curve.json')!=trial['files_sha256']['curve.json']:raise ValueError('analysis learning curve changed')
        curves.setdefault(trial['condition'],[]).append(curve)
    mean_curves={}
    for name,cs in curves.items():
        if len(cs)!=3 or any([r['epoch'] for r in c]!=sampling['epochs'] for c in cs):raise ValueError('analysis common epoch opportunities differ')
        points=[]
        for ci,epoch in enumerate(sampling['epochs']):
            entry={'epoch':epoch}
            for split in ('train','dev'):
                entry[split]={}
                for key,parts in (('teacher_kl',('metrics','teacher_kl')),('leaf_kl',('strata','L','teacher_kl')),('ordinary_kl',('strata','O','teacher_kl')),('regret',('same_inventory_decisions','teacher_utility_regret'))):
                    values=[]
                    for c in cs:
                        v=c[ci]['scores'][split]
                        for p in parts:v=v.get(p) if isinstance(v,dict) else None
                        if v is not None:values.append(v)
                    entry[split][key]=float(np.mean(values)) if len(values)==3 else None
            points.append(entry)
        mean_curves[name]=points
    render_curves(out/'learning-curves.html',mean_curves)
    summary=mean_trials(confirmation['trials']);effects={}
    for name,e in confirmation['comparisons']['primary'].items():
        if e['metric']=='teacher_kl':
            baseline=summary[e['second']]
            for p in e['section']:baseline=baseline[p]
            kl=baseline['teacher_kl'];delta=e['mean_difference']
            effects[name]={'absolute_KL_change':delta,'relative_KL_reduction':-delta/kl if kl else None,
                'teacher_weighted_geometric_probability_multiplier':math.exp(-delta),
                'scope':'log-score interpretation; not probability of same prediction or win-rate gain'}
    result={**provenance(root,protocol),'schema':'jungle-search-leaf-analysis-v1','confirmation_mean':summary,
        'descriptive_constant_baselines':baselines,'baseline_train_split':train_split,
        'primary_comparisons':confirmation['comparisons']['primary'],'capacity_descriptive':confirmation['comparisons']['capacity_descriptive'],
        'KL_interpretation':effects,'match_summary':matches['summary'],
        'matches_complete':matches['complete'],'matches_recorded':len(matches['games']),
        'matches_expected':matches['expected_games'],'mean_learning_curves':mean_curves,
        'two_ply_proof':{'rows':proved,'states':proof.states,'horizon_plies':2,'teacher_modal_mismatches':modal_errors,
            'teacher':tactical_errors(rows,teacher,proved),'models':tactical,
            'scope':'complete independent AND/OR rules proof at two plies; absence of proof is not proof of draw'},
        'optimization_steps':sampling['optimization_steps']+features['optimization_steps'],
        'samples_seen':sampling['samples_seen']+features['samples_seen'],'model_forward_repeated':False,'teacher_repeated':False,
        'elapsed_seconds':time.perf_counter()-start}
    write_json(out/'result.json',result)
    return {'passed':True,'two_ply_teacher_mismatches':len(modal_errors),'elapsed_seconds':result['elapsed_seconds']}
