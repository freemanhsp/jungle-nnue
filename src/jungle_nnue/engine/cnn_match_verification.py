"""Saved CNN game audit using independent rules, PV leaf values and terminal proofs."""
from collections import Counter
import json
import random
import statistics
import time
from ..data.development import sha256_file
from .cnn_match import inputs
from .decision_verification import TerminalProof
from .depth_match_verification import audit_turn
from .teacher import write_json
from .verification import digest,independent_moves,independent_play,replay


def verify(root,folder,output):
    if output.exists():raise ValueError('preserve previous CNN verification')
    report=json.loads((folder/'result.json').read_text())
    protocol=root/report['protocol_path'];cfg=json.loads(protocol.read_text())
    if sha256_file(protocol)!=report['protocol_sha256']:raise ValueError('CNN protocol changed')
    for path,expected in report['code_sha256'].items():
        if sha256_file(root/path)!=expected:raise ValueError('CNN run implementation changed')
    models=inputs(root,cfg);proof=TerminalProof(time.perf_counter()+cfg['verification_seconds'])
    max_error=0.;pvs=0;turns=0;claims=0
    def check(p,t,label,settings,move=None):
        nonlocal pvs,turns,max_error,claims
        v=audit_turn(p,t,label,'common',settings,models[label],proof,move)
        pvs+=v['pv_moves'];turns+=1;claims+=v['terminal_proofs'];max_error=max(max_error,v['score_error'])
    if report['schema']=='jungle-cnn-search-probe-v1':
        forward=folder/'forward.json';openings_path=folder/'openings.json'
        if sha256_file(forward)!=report['forward_sha256'] or sha256_file(openings_path)!=report['openings_sha256']:
            raise ValueError('probe inputs changed')
        data=json.loads(forward.read_text())
        error=max(abs(a-b) for p,q in zip(data['probabilities'],data['independent_probabilities']) for a,b in zip(p,q))
        if len(data['states'])!=report['forward_checks'] or error!=report['forward_max_error']:
            raise ValueError('forward evidence differs')
        for row in report['search_rows']:
            p=row['position'];s=row['search'];label=row['evaluator']
            check(p,{'ply_before':p['ply'],'side':p['side'],'evaluator':label,'search':s},label,
                  {'max_depth':row['depth'],'max_nodes':250000})
        for d in ('2','4'):
            rs=[r for r in report['search_rows'] if str(r['depth'])==d]
            medians={label:statistics.median(r['search']['seconds'] for r in rs if r['evaluator']==label) for label in models if label in ('cnn-h64-soft','f1-h64-soft','handcrafted')}
            if medians!=report['estimates'][d]['median_seconds']:raise ValueError('cost summary differs')
            complete=all(r['search']['completed_depth']==int(d) or
                         r['search']['stop_reason']=='proven_win' and r['search']['value']>=10000-r['search']['completed_depth'] for r in rs)
            forecast=sum(medians.values())*8*200*cfg['forecast_safety_factor']
            if (complete!=report['estimates'][d]['complete'] or
                    forecast!=report['estimates'][d]['forecast_12_games_seconds']):
                raise ValueError('depth cost/completion summary differs')
        choice=4 if report['estimates']['4']['complete'] and report['estimates']['4']['forecast_12_games_seconds']<=cfg['match_seconds'] else 2
        if choice!=report['chosen_common_depth']:raise ValueError('cost-based depth choice differs')
        games_checked=0
    else:
        openings=json.loads((root/cfg['inputs']['openings']['path']).read_text())['games']
        for i,opening in enumerate(openings):
            states=replay(opening);p=states[0];rng=random.Random(cfg['opening_seed']+i)
            for q in states[1:]:
                p=independent_play(p,rng.choice(sorted(independent_moves(p))))
                if p!=q:raise ValueError('new opening differs from frozen RNG')
            if len(states)-1!=cfg['opening_lengths'][i]:raise ValueError('new opening length differs')
        inventory=[f'pair{k}-opening{i}-swap{s}' for k in range(3) for i in range(2) for s in (0,1)]
        if [g['id'] for g in report['games']]!=inventory[:len(report['games'])]:
            raise ValueError('match inventory differs')
        for item in report['games']:
            path=root/item['path']
            if sha256_file(path)!=item['sha256']:raise ValueError('game changed')
            record=json.loads(path.read_text());states=replay(record['log']);oi=item['opening_index'];swap=item['swap']
            first,second=item['pair'];black,white=(first,second) if swap else (second,first)
            opening=openings[oi];offset=len(opening['moves'])
            pair_index=int(item['id'].split('-')[0][4:])
            if (item['pair']!=cfg['pairs'][pair_index] or (black,white)!=(record['black'],record['white']) or
                    record['log']['initial']!=opening['initial'] or record['log']['moves'][:offset]!=opening['moves'] or
                    record['opening_sha256']!=digest(states[offset]) or len(record['turns'])!=len(states)-1-offset):
                raise ValueError('color/opening/turn binding differs')
            for index,t in enumerate(record['turns']):
                p=states[offset+index];label=black if p['side']==1 else white
                if (t['position_sha256']!=digest(p) or t['limits']['max_depth']!=cfg['search']['max_depth'] or
                        t['limits']['max_nodes']>cfg['search']['max_nodes'] or
                        t['search']['nodes']>t['limits']['max_nodes'] or
                        t['limits']['time_limit']>cfg['search']['time_limit']):
                    raise ValueError('common search budget/state differs')
                s=t['search'];d=s['completed_depth']
                if d!=cfg['search']['max_depth'] and s['stop_reason']!='proven_win':
                    raise ValueError('common depth was truncated')
                check(p,t,label,cfg['search'],record['log']['moves'][offset+index]['move'])
            if (item['result']!=record['log']['result'] or item['complete']!=record['complete'] or
                    item['turns']!=len(record['turns']) or item['completed_depth_counts']!=
                    dict(Counter(str(t['search']['completed_depth']) for t in record['turns']))):
                raise ValueError('result/depth summary differs')
            expected_nodes=sum(t['search']['nodes'] for t in record['turns'])+(record.get('rejected_search') or {}).get('search',{}).get('nodes',0)
            if item['nodes']!=expected_nodes:raise ValueError('saved node count differs')
        summary={}
        for first,second in cfg['pairs']:
            rows=[g for g in report['games'] if g['pair']==[first,second] and g['complete']]
            wins=losses=draws=0
            for g in rows:
                winner=g['result']['winner']
                if not winner:draws+=1
                elif (g['black'] if winner==1 else g['white'])==first:wins+=1
                else:losses+=1
            summary[first+' / '+second]={'games':len(rows),'wins':wins,'draws':draws,'losses':losses,
                                       'score_fraction':(wins+.5*draws)/len(rows) if rows else None}
        if report['summary']!=summary:raise ValueError('WDL summary differs')
        if report['nodes']!=sum(g['nodes'] for g in report['games']):raise ValueError('total nodes differ')
        if report['complete']!=(len(report['games'])==12 and all(g['complete'] for g in report['games'])):
            raise ValueError('completion claim differs')
        games_checked=len(report['games'])
    result={'schema':'jungle-cnn-common-verification-v1','result_sha256':sha256_file(folder/'result.json'),
            'games_checked':games_checked,'search_turns_checked':turns,'pv_moves_checked':pvs,
            'terminal_claims_proved':claims,'terminal_proof_states':proof.states,'max_score_error':max_error,
            'new_training':False,'old_D_E_opened':False,
            'scope':'independent all-target rules/replay/paired openings, all selected PV leaves and terminal AND/OR claims'}
    write_json(output,result);return result
