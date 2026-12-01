"""One-time new confirmation and bounded common-search transfer comparisons."""
from collections import Counter
import gzip
import json
import statistics
import time

from .data.development import sha256_file
from .data.standard_dataset import native_config, request, verify_generation
from .data.supervision_study import committed_config, provenance
from .engine.cnn_match import play_game, summarize as match_summary
from .engine.depth_match import deep_accepted
from .engine.depth_match_verification import audit_turn
from .engine.decision_verification import TerminalProof, flip_move
from .engine.evaluation import handcrafted
from .engine.game import Game
from .engine.rules import Move, Position
from .engine.search import search, MATE
from .engine.teacher import write_json
from .engine.teacher_v2 import batch, audit
from .engine.verification import replay, digest
from .method_transfer import bindings, Evaluator, scores
from .standard_confirmation import confirmed_rows


def frozen(root,cfg):
    bindings(root,cfg)
    freeze=json.loads((root/cfg['inputs']['freeze']['path']).read_text())
    if freeze['schema']!='jungle-method-transfer-freeze-v1' or freeze['confirmation_opened']:
        raise ValueError('invalid transfer freeze')
    if len({(r['condition'],r['seed']) for r in freeze['models']})!=len(freeze['models']):
        raise ValueError('duplicate frozen candidate')
    if {(r['condition'],r['seed']) for r in freeze['models']}!={(c,s) for c in cfg['conditions'] for s in cfg['seeds']}:
        raise ValueError('frozen candidate inventory differs')
    for key in ('manifest','structure','package'):
        if freeze['target_inputs'][key]!=cfg['inputs'][key]: raise ValueError('freeze target association differs')
    for r in freeze['models']:
        for path,key in [('path','sha256'),('checkpoint_path','checkpoint_sha256')]:
            if sha256_file(root/r[path])!=r[key]: raise ValueError('frozen transfer weight changed')
        Evaluator(root,r)
    for item in freeze['training_inputs']:
        if sha256_file(root/item['path'])!=item['sha256']: raise ValueError('frozen training input changed')
    return freeze


def confirmation(root,protocol):
    cfg=committed_config(root,protocol); freeze=frozen(root,cfg)
    output=root/cfg['output']; output.mkdir(parents=True,exist_ok=False); started=time.perf_counter()
    package=json.loads((root/cfg['inputs']['package']['path']).read_text())
    candidates=json.loads((root/cfg['inputs']['structure']['path']).read_text())
    expected=[c for c in package['candidates'] if package['split_plan']['assignments'].get(c['episode_id'],{}).get('role')=='confirmation']
    if candidates!=expected or len(candidates)!=cfg['candidate_count']:
        raise ValueError('fresh confirmation structure differs')
    episodes={e['id']:e for e in package['games']}
    requests=[request(c,episodes[c['episode_id']],'root',cfg['visits']) for c in candidates]
    native=native_config(root,cfg)
    result,responses=batch(root,native,cfg['teacher_batch_name'],requests,cfg['teacher_seconds'])
    if not result['complete']: raise ValueError('confirmation transport incomplete; preserve outputs')
    counts=Counter()
    for req,res in zip(requests,responses):
        a=audit(req,res,independent=True); counts['responses']+=1
        counts['replayed_moves']+=len(req['moves']); counts['pv_halfmoves']+=a['pv_halfmoves_audited']
    by_id={r['id']:r for r in responses}
    all_rows,rows,decisions=confirmed_rows(package,candidates,by_id)
    write_json(output/'rows.json',all_rows);write_json(output/'decisions.json',decisions)
    trials=[]
    for item in freeze['models']:
        evaluator=Evaluator(root,item); p=[evaluator.model.predict(r) for r in rows]
        path=output/(item['condition']+f'-seed{item["seed"]}.json.gz')
        with gzip.open(path,'wt') as stream: json.dump({'ids':[r['id'] for r in rows],'probabilities':p},stream)
        trial={'condition':item['condition'],'seed':item['seed'],**scores(rows,p,decisions),
               'prediction_path':path.relative_to(root).as_posix(),'prediction_sha256':sha256_file(path)}
        trials.append(trial)
        print('confirmation',item['condition'],item['seed'],round(trial['metrics']['teacher_kl'],6),flush=True)
    raw=[by_id[r['id']]['neural_system']['side_wld'] for r in rows]
    baselines={'external_raw_cnn':scores(rows,raw,decisions),
               'uniform':scores(rows,[[1/3]*3]*len(rows),decisions),
               'train_prior':scores(rows,[freeze['train_prior']]*len(rows),decisions)}
    report={'schema':'jungle-method-transfer-confirmation-v1',**provenance(root,protocol),'trials':trials,
            'baselines':baselines,'rows':len(rows),'components':len({r['group_id'] for r in rows}),
            'informative_decisions':sum(d['all_children_nonterminal'] and d['gap']>=.05 for d in decisions),
            'same_inventory_informative_decisions':sum(d['all_children_nonterminal'] and d['same_inventory'] and d['gap']>=.05 for d in decisions),
            'teacher_seconds':result['elapsed_seconds'],'teacher_batch_path':native['output']+'/'+cfg['teacher_batch_name'],
            'independent_audit':dict(counts),'rows_sha256':sha256_file(output/'rows.json'),
            'decisions_sha256':sha256_file(output/'decisions.json'),'elapsed_seconds':time.perf_counter()-started,
            'selection_performed':False,'training_performed':False}
    write_json(output/'result.json',report);return report


def verify_confirmation(root,protocol):
    cfg=committed_config(root,protocol);freeze=frozen(root,cfg); output=root/cfg['output']
    if (output/'verification.json').exists(): raise ValueError('preserve confirmation verification')
    report=json.loads((output/'result.json').read_text())
    if report['protocol_sha256']!=sha256_file(protocol): raise ValueError('confirmation protocol changed')
    for name in ('rows','decisions'):
        if sha256_file(output/(name+'.json'))!=report[name+'_sha256']: raise ValueError('confirmation labels changed')
    rows=[r for r in json.loads((output/'rows.json').read_text()) if not r['terminal']]
    decisions=json.loads((output/'decisions.json').read_text())
    native=root/report['teacher_batch_path']; transport=json.loads((native/'result.json').read_text())
    for name,value in transport['transport_sha256'].items():
        if sha256_file(native/name)!=value: raise ValueError('teacher transport changed')
    responses={r['id']:r for r in map(json.loads,(native/'responses.jsonl').read_text().splitlines())}
    if [(r['condition'],r['seed']) for r in report['trials']]!=[(r['condition'],r['seed']) for r in freeze['models']]:
        raise ValueError('saved candidate inventory differs')
    for r in rows:
        w=responses[r['id']]['search_stages'][0]['values']['white_wld']
        expected=w if r['position']['side']==-1 else [w[1],w[0],w[2]]
        if r['target_wld']!=expected: raise ValueError('independent teacher perspective differs')
    vectors=0
    for trial in report['trials']:
        path=root/trial['prediction_path']
        if sha256_file(path)!=trial['prediction_sha256']: raise ValueError('saved prediction changed')
        with gzip.open(path,'rt') as stream: saved=json.load(stream)
        if saved['ids']!=[r['id'] for r in rows]: raise ValueError('prediction row order differs')
        actual=scores(rows,saved['probabilities'],decisions)
        if any(trial[k]!=v for k,v in actual.items()): raise ValueError('saved metrics differ')
        vectors+=len(rows)
    expected_baselines={'external_raw_cnn':scores(rows,[responses[r['id']]['neural_system']['side_wld'] for r in rows],decisions),
                       'uniform':scores(rows,[[1/3]*3]*len(rows),decisions),
                       'train_prior':scores(rows,[freeze['train_prior']]*len(rows),decisions)}
    if report['baselines']!=expected_baselines: raise ValueError('saved baselines differ')
    result={'trials':len(report['trials']),'vectors':vectors,'result_sha256':sha256_file(output/'result.json'),
            'saved_metrics_recomputed':True,'inference_repeated':False}
    write_json(output/'verification.json',result);return result


def evaluators(root,cfg):
    freeze=frozen(root,cfg)
    models={name:Evaluator(root,next(r for r in freeze['models'] if r['condition']==condition and r['seed']==1729))
            for name,condition in cfg['evaluators'].items()}
    models['handcrafted']=handcrafted
    return models


def openings(root,cfg):
    package=json.loads((root/cfg['inputs']['package']['path']).read_text()); result=[]
    for identifier in cfg['opening_episode_ids']:
        episode=next(e for e in package['games'] if e['id']==identifier)
        if package['split_plan']['assignments'][identifier]['role']!='confirmation': raise ValueError('non-predetermined opening')
        game=Game(Position.from_dict(episode['log']['initial']))
        for m in episode['log']['moves'][:16]:game.push(Move(*m['move']))
        result.append(game.to_dict())
    return result


def probe(root,protocol):
    cfg=committed_config(root,protocol); models=evaluators(root,cfg)
    output=root/cfg['output'];output.mkdir(parents=True,exist_ok=False);start=time.perf_counter(); rows=[]
    for depth in (2,4):
        for i,g in enumerate(openings(root,cfg)[:2]):
            for name,evaluator in models.items():
                s=search(Position.from_dict(g['final']),evaluator,max_depth=depth,max_nodes=250000,time_limit=10.)
                rows.append({'depth':depth,'case':i,'position':g['final'],'evaluator':name,'search':s.to_dict()})
                print('cost',depth,i,name,round(s.seconds,3),s.completed_depth,flush=True)
    estimates={}
    games_per_pair=len(cfg['opening_episode_ids'])*2
    participation=Counter(name for pair in cfg['pairs'] for name in pair)
    for depth in (2,4):
        selected=[r for r in rows if r['depth']==depth]
        medians={name:statistics.median(r['search']['seconds'] for r in selected if r['evaluator']==name) for name in models}
        estimates[str(depth)]={'complete':all(deep_accepted(r['search'],depth) for r in selected),'median_seconds':medians,
                              'forecast_seconds':cfg['safety_factor']*200*games_per_pair*sum(participation[n]*medians[n] for n in participation)}
    chosen=4 if estimates['4']['complete'] and estimates['4']['forecast_seconds']<=cfg['match_seconds'] else 2
    if not estimates[str(chosen)]['complete'] or estimates[str(chosen)]['forecast_seconds']>cfg['match_seconds']:
        raise ValueError('no common complete depth fits cost budget')
    report={'protocol_sha256':sha256_file(protocol),'search_rows':rows,'estimates':estimates,
            'chosen_common_depth':chosen,'elapsed_seconds':time.perf_counter()-start}
    write_json(output/'cost.json',report); return report


def matches(root,protocol):
    cfg=committed_config(root,protocol); models=evaluators(root,cfg);output=root/cfg['output']
    import subprocess
    if subprocess.check_output(['git','show','HEAD:'+cfg['cost_archive']],cwd=root)!=(output/'cost.json').read_bytes():
        raise ValueError('commit actual cost before matches')
    cost=json.loads((output/'cost.json').read_text())
    if cost['protocol_sha256']!=sha256_file(protocol): raise ValueError('match cost protocol differs')
    settings={'max_depth':cost['chosen_common_depth'],'max_nodes':250000,'time_limit':10.}
    selected=openings(root,cfg);folder=output/'games';folder.mkdir();start=time.perf_counter();deadline=start+cfg['match_seconds']
    games=[];used=0
    for k,(first,second) in enumerate(cfg['pairs']):
        for i,g in enumerate(selected):
            for swap in (0,1):
                identifier=f'pair{k}-opening{i}-swap{swap}';path=folder/(identifier+'.json')
                black,white=(first,second) if swap else (second,first)
                record,nodes=play_game(g,black,white,models,settings,deadline,cfg['match_nodes']-used,lambda r:write_json(path,r))
                record.update(id=identifier,pair=[first,second],opening_index=i,swap=swap);write_json(path,record);used+=nodes
                games.append({'id':identifier,'pair':[first,second],'opening_index':i,'swap':swap,'black':black,'white':white,
                              'path':path.relative_to(root).as_posix(),'sha256':sha256_file(path),'nodes':nodes,
                              'complete':record['complete'],'result':record['log']['result']})
                write_json(output/'progress.json',{'games':games,'nodes':used})
                print(identifier,record['log']['result'],flush=True)
                if not record['complete']: raise ValueError('match incomplete; preserve progress')
    report={'protocol_sha256':sha256_file(protocol),'cost_sha256':sha256_file(output/'cost.json'),'settings':settings,
            'games':games,'pairs':cfg['pairs'],'summary':match_summary(games,cfg['pairs']),'nodes':used,'elapsed_seconds':time.perf_counter()-start}
    write_json(output/'result.json',report);return report


def verify_matches(root,protocol):
    cfg=committed_config(root,protocol);models=evaluators(root,cfg);output=root/cfg['output']
    report=json.loads((output/'result.json').read_text());selected=openings(root,cfg)
    if (output/'verification.json').exists(): raise ValueError('preserve match verification')
    inventory=[f'pair{k}-opening{i}-swap{s}' for k in range(len(cfg['pairs'])) for i in range(len(selected)) for s in (0,1)]
    if [r['id'] for r in report['games']]!=inventory or report['pairs']!=cfg['pairs']:
        raise ValueError('match inventory differs')
    if report['protocol_sha256']!=sha256_file(protocol) or report['cost_sha256']!=sha256_file(output/'cost.json'):
        raise ValueError('match protocol/cost changed')
    counts=Counter();proof=TerminalProof(time.perf_counter()+cfg['verification_seconds']); maximum=0.
    for item in report['games']:
        path=root/item['path']
        if sha256_file(path)!=item['sha256']: raise ValueError('match record changed')
        record=json.loads(path.read_text()); states=replay(record['log']);opening=selected[item['opening_index']]
        pair=cfg['pairs'][int(item['id'].split('-')[0][4:])]
        black,white=pair if item['swap'] else pair[::-1]
        if item['pair']!=pair or (item['black'],item['white'])!=(black,white) or (record['black'],record['white'])!=(black,white):
            raise ValueError('paired colors/evaluator identity differs')
        if record['log']['moves'][:16]!=opening['moves'] or states[16]!=opening['final']:
            raise ValueError('paired opening differs')
        if len(record['turns'])!=len(states)-17 or not record['complete']: raise ValueError('incomplete match record')
        for i,t in enumerate(record['turns']):
            p=states[16+i];name=item['black'] if p['side']==1 else item['white']
            if t['position_sha256']!=digest(p) or not deep_accepted(t['search'],report['settings']['max_depth']):
                raise ValueError('incomplete common search')
            limits=t['limits']
            if limits['max_depth']!=report['settings']['max_depth'] or limits['max_nodes']>report['settings']['max_nodes'] or limits['time_limit']>report['settings']['time_limit']:
                raise ValueError('common actual limits differ')
            a=audit_turn(p,t,name,'common',report['settings'],models[name],proof,record['log']['moves'][16+i]['move'])
            counts['turns']+=1;counts['pv_moves']+=a['pv_moves'];maximum=max(maximum,a['score_error'])
        if item['result']!=record['log']['result'] or item['nodes']!=sum(t['search']['nodes'] for t in record['turns']):
            raise ValueError('game totals differ')
    if report['summary']!=match_summary(report['games'],cfg['pairs']): raise ValueError('match aggregate differs')
    if report['nodes']!=sum(r['nodes'] for r in report['games']): raise ValueError('match node total differs')
    result={'games':len(report['games']),'checks':dict(counts),'maximum_score_error':maximum,
            'result_sha256':sha256_file(output/'result.json'),'search_repeated':False}
    write_json(output/'verification.json',result);return result


def tactical(root,protocol):
    cfg=committed_config(root,protocol);models=evaluators(root,cfg)
    output=root/cfg['tactical_output'];output.mkdir(parents=True,exist_ok=False)
    cases=json.loads((root/cfg['inputs']['tactical_cases']['path']).read_text())['cases']
    tables=[json.loads(line) for line in (root/cfg['inputs']['tactical_tables']['path']).read_text().splitlines()]
    oracle={t['case']:t for t in tables if t['evaluator']=='terminal-only' and t['depth']==4}
    start=time.perf_counter();deadline=start+cfg['tactical_seconds'];rows=[];stopped=False
    for depth in (2,4):
        for case in cases:
            for name,evaluator in models.items():
                remaining=deadline-time.perf_counter()
                if remaining<=0:stopped=True;break
                p=Position.from_dict(case['position'])
                s=search(p,evaluator,max_depth=depth,max_nodes=250000,time_limit=min(10.,remaining))
                reference=oracle[case['id']];value=next(r['value'] for r in reference['rows'] if r['move']==s.move.to_list())
                avoidable=max(r['value'] for r in reference['rows'])>-MATE+4
                rows.append({'case':case['id'],'depth':depth,'evaluator':name,'position':case['position'],
                             'static_value':evaluator(p),'search':s.to_dict(),'complete':deep_accepted(s.to_dict(),depth),
                             'four_ply_terminal_reference':value,'avoidable_four_ply_loss':value<=-MATE+4 and avoidable})
                if len(rows)%12==0:write_json(output/'progress.json',{'rows':len(rows),'elapsed_seconds':time.perf_counter()-start})
            if stopped:break
        if stopped:break
    proof=TerminalProof(time.perf_counter()+cfg['verification_seconds']);counts=Counter();maximum=0.
    for row in rows:
        if not row['complete']:counts['incomplete_searches']+=1;continue
        p=row['position'];t={'ply_before':p['ply'],'side':p['side'],'evaluator':row['evaluator'],'search':row['search']}
        a=audit_turn(p,t,row['evaluator'],'tactical',{'max_depth':row['depth'],'max_nodes':250000},models[row['evaluator']],proof)
        counts['verified_searches']+=1;counts['pv_moves']+=a['pv_moves'];maximum=max(maximum,a['score_error'])
    summary={};mirrors={}
    for name in models:
        for depth in (2,4):
            selected=[r for r in rows if r['evaluator']==name and r['depth']==depth and r['complete']]
            summary[name+f'/depth{depth}']={'complete_searches':len(selected),'avoidable_four_ply_loss_choices':sum(r['avoidable_four_ply_loss'] for r in selected)}
        selected={r['case']:r for r in rows if r['evaluator']==name and r['depth']==2}
        pairs=[(r,selected[k+'-mirror']) for k,r in selected.items() if k+'-mirror' in selected]
        mirrors[name]={'pairs':len(pairs),'mean_absolute_static_value_difference':statistics.mean(abs(a['static_value']-b['static_value']) for a,b in pairs),
                       'depth2_chosen_mirror_agreement':sum(flip_move(a['search']['move'])==b['search']['move'] for a,b in pairs),
                       'interpretation':'chosen move disagreement can include tied optima; it does not prove disjoint best sets'}
    result={'protocol_sha256':sha256_file(protocol),'rows':rows,'summary':summary,'mirrors':mirrors,'complete':len(rows)==len(cases)*2*len(models),
            'independent_audit':dict(counts),'maximum_score_error':maximum,'elapsed_seconds':time.perf_counter()-start,
            'scope':'previously observed failure and artificial cases; diagnostic only, no model selection or fresh-strength claim'}
    write_json(output/'result.json',result);return result


def opening_values(root,protocol):
    cfg=committed_config(root,protocol);freeze=frozen(root,cfg)
    package=json.loads((root/cfg['inputs']['package']['path']).read_text())
    episodes={e['id']:e for e in package['games']};candidates=[]
    for episode in episodes.values():
        if package['split_plan']['assignments'].get(episode['id'],{}).get('role')!='confirmation':continue
        game=Game(Position.from_dict(episode['log']['initial']))
        for m in episode['log']['moves'][:16]:game.push(Move(*m['move']))
        candidates.append({'id':episode['id']+'-opening16','episode_id':episode['id'],'slot':16,'kind':'anchor',
                           'parent_id':None,'move':None,'position':game.position.to_dict()})
    output=root/cfg['opening_values_output'];output.mkdir(parents=True,exist_ok=False)
    requests=[request(c,episodes[c['episode_id']],'root') for c in candidates];native=native_config(root,cfg)
    result,responses=batch(root,native,cfg['opening_values_batch'],requests,cfg['opening_values_seconds'])
    if not result['complete']:raise ValueError('opening teacher batch incomplete')
    for req,res in zip(requests,responses):audit(req,res,independent=True)
    by_id={r['id']:r for r in responses};_,rows,decisions=confirmed_rows(package,candidates,by_id)
    trials=[]
    for item in freeze['models']:
        model=Evaluator(root,item);p=[model.model.predict(r) for r in rows]
        trials.append({'condition':item['condition'],'seed':item['seed'],**scores(rows,p,decisions),
                       'probabilities':p})
    raw=[by_id[r['id']]['neural_system']['side_wld'] for r in rows]
    report={'protocol_sha256':sha256_file(protocol),'rows':rows,'trials':trials,
            'raw_cnn':scores(rows,raw,decisions),'raw_probabilities':raw,'teacher_seconds':result['elapsed_seconds'],
            'scope':'eight predetermined public-prefix positions; extrapolation diagnostic, not independent confirmation or tuning',
            'selection_performed':False}
    write_json(output/'result.json',report);return report
