"""Restore the completed confirmation report from saved native and model outputs."""
import datetime
import gzip
import json
import time
from .data.development import sha256_file
from .data.standard_dataset import request
from .data.standard_training_inputs import load
from .data.supervision_study import committed_config
from .engine.teacher import write_json
from .engine.teacher_v2 import audit
from .standard_confirmation import bound_inputs, confirmed_rows, summary, comparisons
from .standard_evaluation import teacher_scores, decision_scores


def recover(root,protocol):
    cfg=committed_config(root,protocol); start=time.perf_counter()
    for item in cfg['inputs'].values():
        if sha256_file(root/item['path'])!=item['sha256']: raise ValueError('recovery input changed')
    original_path=root/cfg['original_protocol']; original=json.loads(original_path.read_text()); freeze=bound_inputs(root,original)
    folder=root/original['output']; target=folder/'result.json'
    if target.exists(): raise ValueError('preserve existing confirmation result')
    package=json.loads((root/original['inputs']['package']['path']).read_text()); candidates=json.loads((root/original['inputs']['structure']['path']).read_text())
    native=root/cfg['native_batch']; native_result=json.loads((native/'result.json').read_text())
    requests=[json.loads(s) for s in (native/'requests.jsonl').read_text().splitlines()]; responses=[json.loads(s) for s in (native/'responses.jsonl').read_text().splitlines()]
    if not native_result['complete'] or len(requests)!=len(candidates) or len(responses)!=len(candidates): raise ValueError('incomplete saved native batch')
    episodes={e['id']:e for e in package['games']}; history=pvs=0
    for c,req,res in zip(candidates,requests,responses):
        if req!=request(c,episodes[c['episode_id']],'root',64): raise ValueError('saved request lineage differs')
        audit(req,res,independent=True); history+=len(req['moves'])
        pvs+=sum(len(r['pv_halfmoves']) for stage in res['search_stages'] for r in stage['analysis'])
    all_rows,rows,decisions=confirmed_rows(package,candidates,{r['id']:r for r in responses})
    if json.loads((folder/'rows.json').read_text())!=all_rows or json.loads((folder/'decisions.json').read_text())!=decisions: raise ValueError('saved confirmation rows differ')
    trials=[]
    for item in freeze['models']:
        path=folder/(item['condition']+'-seed'+str(item['seed'])+'.json.gz')
        with gzip.open(path,'rt') as stream: saved=json.load(stream)
        if saved['ids']!=[r['id'] for r in rows]: raise ValueError('prediction membership differs')
        trials.append({'condition':item['condition'],'seed':item['seed'],'metrics':teacher_scores(rows,saved['probabilities']),
                       'decisions':decision_scores(rows,saved['probabilities'],decisions),'prediction_path':path.relative_to(root).as_posix(),'prediction_sha256':sha256_file(path)})
    training=load(root,json.loads((root/original['inputs']['manifest']['path']).read_text()))['train'];mass=sum(r['weight'] for r in training)
    prior=[sum(r['weight']*r['target_wld'][k] for r in training)/mass for k in range(3)];baselines={}
    for name,values in [('uniform',[1/3]*3),('training_component_prior',prior)]:
        baselines[name]={'wld':values,'metrics':teacher_scores(rows,[values]*len(rows)),'decisions':decision_scores(rows,[values]*len(rows),decisions)}
    report={'schema':'jungle-standard-confirmation-v1','protocol_path':cfg['original_protocol'],'protocol_sha256':sha256_file(original_path),
            'freeze_sha256':original['inputs']['freeze']['sha256'],'trials':trials,'summary':summary(trials),'comparisons':comparisons(trials),'baselines':baselines,
            'rows':len(rows),'terminal_rows_excluded':len(all_rows)-len(rows),'components':len({r['group_id'] for r in rows}),
            'nonterminal_decisions':sum(d['all_children_nonterminal'] for d in decisions),
            'informative_decisions':sum(d['all_children_nonterminal'] and d['gap']>=.05 for d in decisions),
            'same_inventory_informative_decisions':sum(d['all_children_nonterminal'] and d['gap']>=.05 and d['same_inventory'] for d in decisions),
            'teacher_batch_path':cfg['native_batch'],'teacher_seconds':native_result['elapsed_seconds'],
            'independent_audit':{'teacher_history_turns':history,'pv_halfmoves':pvs,'complete_move_sets':len(responses)},
            'rows_sha256':sha256_file(folder/'rows.json'),'decisions_sha256':sha256_file(folder/'decisions.json'),
            'elapsed_seconds':None,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'model_selection_performed':False,'training_performed':False,
            'recovery':{'protocol_sha256':sha256_file(protocol),'seconds':time.perf_counter()-start,'teacher_repeated':False,'model_inference_repeated':False,'original_batch_wall_time_not_saved':True}}
    report['artifact_bytes']=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())+sum(p.stat().st_size for p in native.rglob('*') if p.is_file())
    if report['artifact_bytes']>original['artifact_bytes']: raise ValueError('confirmation storage budget exceeded')
    write_json(target,report);return report
