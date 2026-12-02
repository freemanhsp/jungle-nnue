"""Metadata-fixed replay of observed C losses; never a training/holdout source."""
from collections import Counter
import json
import time

from .data.development import sha256_file
from .data.standard_dataset import request, native_config
from .data.teacher_session import TeacherSession
from .data.teacher_pv_prefix import audited_copy
from .data.supervision_study import committed_config, provenance
from .engine.decision_diagnostic import rank_moves, NodeBudget
from .engine.decision_verification import check_table
from .engine.evaluation import handcrafted
from .engine.game import Game
from .engine.rules import Position, Move, adjudicate
from .engine.search import MATE
from .engine.teacher import write_json
from .engine.teacher_v2 import label, audit
from .method_transfer import bindings, Evaluator


def cases(root, cfg):
    result = json.loads((root/cfg['inputs']['matches']['path']).read_text()); losses = []
    for item in result['games']:
        if 'C' not in item['pair']:
            continue
        side = 1 if item['black']=='C' else -1
        if item['result']['winner']==-side:
            losses.append(item)
    if len(losses)!=7:
        raise ValueError('seven observed C losses required')
    controls = []; used = set()
    for loss in losses:
        eligible = [g for g in result['games'] if g['pair']==loss['pair'] and g['result']['winner']==0 and g['id'] not in used]
        control = min(eligible,key=lambda g:(g['opening_index']!=loss['opening_index'],g['black']!=loss['black'],abs(g['opening_index']-loss['opening_index']),g['id']))
        used.add(control['id']); controls.append(control)
    selected = []
    for kind, items in [('loss',losses),('draw-control',controls)]:
        for item in items:
            if sha256_file(root/item['path'])!=item['sha256']:
                raise ValueError('old match log changed')
            record = json.loads((root/item['path']).read_text()); game = Game.replay(record['log'])
            indices = [i for i,t in enumerate(record['turns']) if t['evaluator']=='C']
            choices = [('penultimate',indices[-2]),('final',indices[-1])]
            if kind=='loss':
                choices.insert(0,('antepenultimate',indices[-3]))
            for reason, i in choices:
                identifier = item['id']+'-turn'+str(i)
                if any(c['id']==identifier for c in selected):
                    next(c for c in selected if c['id']==identifier)['reasons'].append(reason); continue
                slot = record['opening_plies']+i; p = game.positions[slot]; turn = record['turns'][i]
                if p.ply!=turn['ply_before'] or p.side!=turn['side']:
                    raise ValueError('old turn attached to wrong position')
                selected.append({'id':identifier,'kind':kind,'reasons':[reason],'episode_id':item['id'], 'slot':slot,
                                 'position':p.to_dict(),'source':item,'source_search':turn['search']})
    return selected


def run(root, protocol):
    cfg = committed_config(root,protocol); bindings(root,cfg); output=root/cfg['output']; output.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter(); deadline=start+cfg['limits']['seconds']; selected=cases(root,cfg); write_json(output/'cases.json',selected)
    freeze=json.loads((root/cfg['inputs']['old_freeze']['path']).read_text()); c=Evaluator(root,next(m for m in freeze['models'] if m['condition']=='scale-C' and m['seed']==1729))
    models={'C':c,'handcrafted':handcrafted,'terminal-only':lambda p:0.}; tables=[]; counts=Counter(); maximum=0.
    budget=NodeBudget(cfg['limits']['nodes'],min(deadline,start+300))
    reused = cfg.get('reuse_root_tables', False)
    if reused:
        previous_cases=json.loads((root/cfg['inputs']['root_cases']['path']).read_text())
        if previous_cases!=selected:
            raise ValueError('resumed root case inventory differs')
        tables=json.loads((root/cfg['inputs']['root_tables']['path']).read_text())
        write_json(output/'tables.json',tables)
    for case in selected:
        p=Position.from_dict(case['position'])
        for name,depth in [('C',1),('C',2),('C',4),('handcrafted',2),('terminal-only',4)]:
            if reused:
                table=next(t for t in tables if t['case']==case['id'] and t['evaluator']==name and t['depth']==depth)
            else:
                table=rank_moves(p,models[name],depth,max_nodes=250000,budget=budget); table.update(case=case['id'],evaluator=name)
                tables.append(table)
            if not table['complete']:
                raise ValueError('incomplete diagnosis root table; preserve outputs')
            a=check_table({**case,'mirrored':False},table,models[name],deadline)
            maximum=max(maximum,a['max_score_error']); counts.update({k:v for k,v in a.items() if k!='max_score_error'})
        source=next(t for t in tables if t['case']==case['id'] and t['evaluator']=='C' and t['depth']==2)
        score=next(r['value'] for r in source['rows'] if r['move']==case['source_search']['move'])
        if abs(score-case['source_search']['value'])>1e-10 or case['source_search']['move'] not in source['best_moves']:
            raise ValueError('saved two-layer C decision not reproduced')
        write_json(output/'tables.json',tables)
    episodes={c['episode_id']:{'log':json.loads((root/c['source']['path']).read_text())['log']} for c in selected}
    teacher_cases=[c for c in selected if c['kind']=='loss' and any(r in c['reasons'] for r in ('antepenultimate','penultimate'))]
    labels=[]; requests=[]; responses=[];prefix_completions=[]
    cached={}
    if cfg.get('reuse_transport'):
        rr=[json.loads(line) for line in (root/cfg['inputs']['previous_requests']['path']).read_text().splitlines()]
        ss=[json.loads(line) for line in (root/cfg['inputs']['previous_responses']['path']).read_text().splitlines()]
        cached={req['id']:(req,res) for req,res in zip(rr,ss) if res.get('status')=='ok'}
        for prefix in cfg.get('extra_cached_transports',[]):
            rr=[json.loads(line) for line in (root/cfg['inputs'][prefix+'_requests']['path']).read_text().splitlines()]
            ss=[json.loads(line) for line in (root/cfg['inputs'][prefix+'_responses']['path']).read_text().splitlines()]
            cached.update({req['id']:(req,res) for req,res in zip(rr,ss) if res.get('status')=='ok'})
    lower_visits=cfg['stability_visits']
    if not 1<=lower_visits<=64:
        raise ValueError('existing native adapter supports only 1..64 visits')
    with TeacherSession(root,native_config(root,cfg),output/'teacher',deadline) as native:
        def ask(req):
            if req['id'] in cached:
                previous,res=cached[req['id']]
                if previous!=req:
                    raise ValueError('cached teacher request differs')
                res,changes,_=audited_copy(req,res)
            else:
                try:
                    res=native.ask(req,independent=True);changes=[]
                except ValueError as error:
                    if str(error)!='immobile source requires immediate surrender':raise
                    saved=json.loads((native.folder/'responses.jsonl').read_text().splitlines()[-1])
                    res,changes,_=audited_copy(req,saved)
            if changes:
                prefix_completions.append({'request_id':req['id'],'changes':changes})
            return res
        for index,case in enumerate(teacher_cases):
            anchor={**case,'kind':'anchor','parent_id':None,'move':None}
            req=request(anchor,episodes[case['episode_id']],'recommend'); res=ask(req)
            requests.append(req);responses.append(res)
            candidates=[]
            for name,depth in [('C',1),('C',2),('handcrafted',2)]:
                table=next(t for t in tables if t['case']==case['id'] and t['evaluator']==name and t['depth']==depth)
                candidates.append((name+str(depth),case['source_search']['move'] if name=='C' and depth==2 else table['chosen']))
            if res['chosen_move'] is not None:
                candidates.append(('teacher',res['chosen_move']))
            moves=[]
            for _,move in candidates:
                if move not in moves: moves.append(move)
            utilities={}; repeated={}
            for j,move in enumerate(moves):
                child={**anchor,'id':case['id']+'-child'+str(j),'kind':'diagnostic','move':move}
                req=request(child,episodes[case['episode_id']],'root'); rr=ask(req)
                requests.append(req);responses.append(rr); q=label(rr);utilities[str(move)]=q[1]-q[0]
                if index<6:
                    req={**request(child,episodes[case['episode_id']],'root',lower_visits),'id':child['id']+'-v'+str(lower_visits)}
                    higher=ask(req);requests.append(req);responses.append(higher);w=label(higher);repeated[str(move)]=w[1]-w[0]
            best=max(utilities.values()); choices={name:{'move':move,'teacher_parent_utility':utilities[str(move)],'regret':best-utilities[str(move)]} for name,move in candidates}
            stable_pairs=[]
            for i,move in enumerate(moves):
                for second in moves[i+1:]:
                    a,b=str(move),str(second);delta=utilities[a]-utilities[b]
                    if a in repeated and b in repeated and abs(delta)>=.05:
                        stable_pairs.append({'moves':[move,second],'difference64':delta,'difference_lower':repeated[a]-repeated[b],
                                             'direction_stable':delta*(repeated[a]-repeated[b])>0})
            labels.append({'case':case['id'],'choices':choices,'utilities64':utilities,'utilities_lower':repeated,'lower_visits':lower_visits,'stable_pairs':stable_pairs})
            write_json(output/'teacher-comparisons.json',labels)
            print('loss teacher',index+1,'/',len(teacher_cases),flush=True)
        new_teacher_calls=len(native.ids)
    summaries=[]
    for case in selected:
        oracle=next(t for t in tables if t['case']==case['id'] and t['evaluator']=='terminal-only')
        chosen=case['source_search']['move']; value=next(r['value'] for r in oracle['rows'] if r['move']==chosen)
        summaries.append({'case':case['id'],'kind':case['kind'],'reasons':case['reasons'],'ply':case['slot'],
                          'saved_move_four_ply_loss':value<-MATE/2,'all_moves_four_ply_loss':max(r['value'] for r in oracle['rows'])<-MATE/2,
                          'avoidable_four_ply_loss':value<-MATE/2 and max(r['value'] for r in oracle['rows'])>=-MATE/2,
                          'C4_changes_choice':chosen not in next(t for t in tables if t['case']==case['id'] and t['evaluator']=='C' and t['depth']==4)['best_moves']})
    pairs=[p for row in labels for p in row['stable_pairs']]
    static_errors=sum(row['choices']['C1']['regret']>=.05 for row in labels)
    report={**provenance(root,protocol),'cases':summaries,'teacher_comparisons':labels,'teacher_responses':len(responses),
            'PV_prefix_completions':prefix_completions,'new_teacher_calls':new_teacher_calls,'static_errors_in_teacher_subset':static_errors,'search_errors_in_teacher_subset':sum(row['choices']['C2']['regret']>=.05 for row in labels),
            'stable_high_gap_pairs':sum(p['direction_stable'] for p in pairs),'checked_high_gap_pairs':len(pairs),
            'teacher_sorting_gate':bool(pairs and all(p['direction_stable'] for p in pairs)),
            'independent_root_audit':dict(counts),'maximum_score_error':maximum,'elapsed_seconds':time.perf_counter()-start,
            'root_search_repeated':not reused,'scope':'observed-loss diagnostics only; no training, selection or fresh strength claim'}
    report['transport_sha256']={p.name:sha256_file(p) for p in (output/'teacher').iterdir() if p.is_file()}
    report['artifact_bytes']=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    if report['artifact_bytes']>cfg['limits']['artifact_bytes']:
        raise ValueError('diagnosis storage budget exceeded')
    write_json(output/'result.json',report);return report


def stability(root,protocol):
    """Teacher-only gap eligibility; no new model scoring or train-label changes."""
    cfg=committed_config(root,protocol);bindings(root,cfg);output=root/cfg['output'];output.mkdir(parents=True,exist_ok=False)
    original=json.loads((root/cfg['inputs']['diagnosis']['path']).read_text());selected=cases(root,cfg)
    by_case={c['id']:c for c in selected};start=time.perf_counter();deadline=start+cfg['teacher_seconds'];checked=[]
    with TeacherSession(root,native_config(root,cfg),output/'teacher',deadline) as native:
        for row in original['teacher_comparisons']:
            if max(row['utilities64'].values())-min(row['utilities64'].values())<.05:continue
            case=by_case[row['case']];episode={'log':json.loads((root/case['source']['path']).read_text())['log']}
            moves=[]
            for value in row['choices'].values():
                if value['move'] not in moves:moves.append(value['move'])
            lower={}
            for i,move in enumerate(moves):
                candidate={**case,'kind':'diagnostic','move':move,'id':'stable32-'+case['id']+'-'+str(i)}
                req=request(candidate,episode,'root',32)
                try:res=native.ask(req,independent=True)
                except ValueError as error:
                    if str(error)!='immobile source requires immediate surrender':raise
                    res,_,_=audited_copy(req,json.loads((native.folder/'responses.jsonl').read_text().splitlines()[-1]))
                w=label(res);lower[str(move)]=w[1]-w[0]
            pairs=[]
            for i,a in enumerate(moves):
                for b in moves[i+1:]:
                    delta=row['utilities64'][str(a)]-row['utilities64'][str(b)]
                    if abs(delta)<.05:continue
                    d32=lower[str(a)]-lower[str(b)]
                    pairs.append({'moves':[a,b],'difference64':delta,'difference32':d32,
                                  'stable':delta*d32>0 and abs(d32)>=.05})
            checked.append({'case':case['id'],'pairs':pairs,'utilities32':lower});write_json(output/'checked.json',checked)
            print('high-gap teacher stability',len(checked),flush=True)
    pairs=[p for row in checked for p in row['pairs']];fraction=sum(p['stable'] for p in pairs)/len(pairs) if pairs else 0.
    report={**provenance(root,protocol),'checked_parent_groups':len(checked),'checked_pairs':len(pairs),'stable_pairs':sum(p['stable'] for p in pairs),
            'stable_fraction':fraction,'passed':len(checked)>=2 and fraction>=.8,'checks':checked,'teacher_calls':len(native.ids),
            'elapsed_seconds':time.perf_counter()-start,'scope':'post-diagnosis teacher-gap stability supplement; not independent strength confirmation'}
    write_json(output/'result.json',report);return report
