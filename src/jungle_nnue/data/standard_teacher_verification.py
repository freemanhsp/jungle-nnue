"""Saved-output audit using independent all-target rules; never calls the teacher."""

from collections import Counter
import json
import math
import random
import time

from .development import sha256_file
from .standard_teacher import assets, probe_cases, request, unique_cases
from ..engine.evaluation import handcrafted
from ..engine.rules import Position, initial_position
from ..engine.teacher import audit_response, native_state, write_json
from ..engine.verification import digest, exhaustive, independent_moves, independent_outcome, independent_play


def checked_history(log):
    p = log['initial']; states = [p]
    for row in log['moves']:
        p = independent_play(p,row['move'])
        if digest(p)!=row['position_sha256']: raise ValueError('independent history hash differs')
        states.append(p)
    if p!=log['final'] or independent_outcome(p)!=log['result']:
        raise ValueError('independent final state differs')
    return states


def check_pv(p,source,halfmoves):
    for index,square in enumerate(halfmoves):
        if square==-1:
            if index!=len(halfmoves)-1: raise ValueError('PV continued after surrender')
            return
        if independent_outcome(p) is not None: raise ValueError('PV continued after terminal')
        moves = independent_moves(p)
        if source==-1:
            if not 0<=square<63 or p['board'][square]*p['side']<=0: raise ValueError('invalid PV source')
            if not any(s==square for s,t in moves) and halfmoves[index+1:]!=[-1]:
                raise ValueError('immobile PV source without surrender')
            source = square
        else:
            p = independent_play(p,[source,square]); source = -1


def check_response(req,res):
    audit_response(req,res,True)
    p = req['initial']; turns = 0; pv_count = 0
    for move,row in zip(req['moves'],res['replay']):
        if row['selected']!=native_state(Position.from_dict(p),move[0]):
            raise ValueError('independent selection stage differs')
        p = independent_play(p,move); turns += 1
        if row['completed']!=native_state(Position.from_dict(p)): raise ValueError('independent completion stage differs')
    terminal = independent_outcome(p)
    moves = [] if terminal else [list(m) for m in independent_moves(p)]
    if res['moves']!=moves or res['winner']!=(terminal['winner'] if terminal else None):
        raise ValueError('independent all-target move set/outcome differs')
    if terminal is None:
        independent_play(p,res['chosen_move'])
        for stage in res['search_stages']:
            source = -1 if stage['stage']==0 else res['chosen_move'][0]
            for row in stage['analysis']:
                check_pv(p,source,row['pv_halfmoves']); pv_count += len(row['pv_halfmoves'])
    return turns,pv_count


def verify(root,protocol,destination):
    if destination.exists(): raise ValueError('preserve previous verification')
    cfg = json.loads(protocol.read_text()); base = root/cfg['output']; assets(root,cfg)
    analysis = json.loads((base/'analysis.json').read_text())
    generation = json.loads((base/'generation.json').read_text())
    if analysis['protocol_sha256']!=sha256_file(protocol) or sha256_file(base/'package.json')!=analysis['package_sha256']:
        raise ValueError('frozen protocol/package changed')
    for p,h in analysis['code_sha256'].items():
        if sha256_file(root/p)!=h: raise ValueError('frozen implementation changed')
    if generation['package_sha256']!=analysis['package_sha256'] or generation['protocol_sha256']!=analysis['protocol_sha256']:
        raise ValueError('generation binding differs')
    package = json.loads((base/'package.json').read_text()); paths = {}; generation_turns = 0; sampled_turns = 0
    deadline = time.perf_counter()+cfg['limits']['verification_seconds']
    for index,path in enumerate(package['paths']):
        states = checked_history(path['log']); paths[path['id']] = states
        if states[0]!=initial_position().to_dict() or path['seed']!=cfg['generation']['seed']+index:
            raise ValueError('nonstandard initial state or changed seed')
        if path['policy']!=cfg['generation']['policies'][index] or len(states)-1!=len(path['turns']):
            raise ValueError('generation policy/count differs')
        if len(states)-1!=cfg['generation']['max_plies'] and independent_outcome(states[-1]) is None:
            raise ValueError('generation trajectory stopped prematurely')
        rng = random.Random(path['seed'])
        for p,row,turn in zip(states,path['log']['moves'],path['turns']):
            if time.perf_counter()>=deadline: raise ValueError('verification budget exceeded')
            random_action = path['policy']=='random' or rng.random()<cfg['generation']['epsilon']
            if random_action:
                chosen = list(rng.choice(independent_moves(p)))
                if turn['action']!='random' or turn['search'] is not None or chosen!=row['move']:
                    raise ValueError('random recipe differs')
            else:
                value,best = exhaustive(p,2,handcrafted)
                s = turn['search']
                if tuple(row['move']) not in best or abs(value-s['value'])>1e-12 or turn['action']!='hand-depth2':
                    raise ValueError('generation search differs from independent exhaustive optimum')
            generation_turns += 1
    ids = set()
    for c in package['candidates']:
        if c['id'] in ids: raise ValueError('duplicate candidate ID')
        ids.add(c['id']); states = checked_history(c['history']); sampled_turns += len(states)-1
        if c['position']!=states[-1] or c['position_sha256']!=digest(states[-1]) or states[0]!=initial_position().to_dict():
            raise ValueError('candidate not bound to complete standard history')
        if c['kind']=='initial':
            if c['id']!='standard' or len(states)!=1: raise ValueError('invalid root')
        elif c['kind']=='anchor':
            if states!=paths[c['path_id']][:len(states)]: raise ValueError('anchor is not a trajectory prefix')
        elif c['kind']=='alternative':
            parent = next(a for a in package['candidates'] if a['id']==c['parent_id'])
            if c['history']['moves'][:-1]!=parent['history']['moves']: raise ValueError('branch lost parent history')
            p = parent['position']; options = independent_moves(p)
            trajectory = next(a for a in package['paths'] if a['id']==c['path_id'])
            continuation = trajectory['log']['moves'][p['ply']]['move'] if p['ply']<len(trajectory['log']['moves']) else None
            options = [m for m in options if list(m)!=continuation]
            # Recover index from saved path order, including repeated policies.
            index = next(i for i,a in enumerate(package['paths']) if a['id']==c['path_id'])
            rng = random.Random(cfg['generation']['seed']+10000*(index+1)+p['ply'])
            chosen = rng.sample(options,min(cfg['generation']['alternatives'],len(options)))
            j = int(c['id'].rsplit('-alt',1)[1])
            if c['history']['moves'][-1]['move']!=list(chosen[j]): raise ValueError('alternative recipe differs')
        else: raise ValueError('unknown candidate kind')
    expected_ids = {'standard'}
    for path in package['paths']:
        end = path['log']['final']['ply']
        slots = sorted({s for s in cfg['generation']['sample_plies'] if s<=end}|{end})
        for slot in slots:
            identifier = f"{path['id']}-ply{slot}"; expected_ids.add(identifier)
            p = paths[path['id']][slot]
            if independent_outcome(p) is not None: continue
            moves = independent_moves(p)
            count = len(moves)-(slot<end)
            expected_ids.update(identifier+f'-alt{j}' for j in range(min(cfg['generation']['alternatives'],count)))
    if ids!=expected_ids or len(paths)!=6: raise ValueError('candidate/path inventory differs')
    batches = []; records = []; teacher_turns = pv_count = 0
    for name in analysis['batch_sha256']:
        if sha256_file(base/name/'result.json')!=analysis['batch_sha256'][name]: raise ValueError('batch changed')
        batch = json.loads((base/name/'result.json').read_text()); batches.append(batch)
        for attempt in batch['attempts']:
            prefix = root/attempt['prefix']
            for suffix,h in attempt['sha256'].items():
                if sha256_file(prefix.with_suffix(suffix))!=h: raise ValueError('native transport changed')
            transport = [json.loads(s) for s in prefix.with_suffix('.responses.jsonl').read_text().splitlines() if s.strip()]
            saved = [r['response'] for r in batch['records'] if r['attempt']==batch['attempts'].index(attempt) and r['response'] is not None]
            if transport!=saved: raise ValueError('batch lost or changed native response')
        records.extend(batch['records'])
        for r in batch['records']:
            if r['status']=='ok':
                turns,pvs = check_response(r['request'],r['response']); teacher_turns += turns; pv_count += pvs
    expected_pilot = [request(c,v) for c in probe_cases(package) for v in (32,64)]
    if [r['request'] for r in batches[0]['records']]!=expected_pilot: raise ValueError('pilot inventory differs')
    known = {r['request']['id'] for r in batches[0]['records'] if r['status']=='ok' and r['request']['visits']==64}
    if len(batches)>1 and [r['request'] for r in batches[1]['records']]!=[request(c,64) for c in unique_cases(package) if request(c,64)['id'] not in known]:
        raise ValueError('main inventory changed or pilot was repeated')
    cost = json.loads((base/'cost-decision.json').read_text())
    if cost['pilot_result_sha256']!=sha256_file(base/'pilot/result.json') or cost['protocol_sha256']!=sha256_file(protocol):
        raise ValueError('cost gate binding differs')
    costs = [r['response']['neural_seconds']+sum(s['seconds'] for s in r['response']['search_stages'])
             for r in batches[0]['records'] if r['status']=='ok' and r['request']['visits']==64 and r['response']['winner'] is None]
    if costs:
        total = sum(r['response'].get('neural_seconds',0)+sum(s['seconds'] for s in r['response'].get('search_stages',[]))
                    for r in batches[0]['records'] if r['response'] is not None)
        overhead = max(0,batches[0]['elapsed_seconds']-total)
        remaining = sum(request(c,64)['id'] not in known for c in unique_cases(package))
        forecast = max(costs)*2*remaining+overhead*cfg['limits']['max_processes']
        if abs(forecast-cost['forecast_seconds'])>1e-9: raise ValueError('cost calculation differs')
        proceed = all(r['status']=='ok' for r in batches[0]['records']) and forecast<=cfg['limits']['main_seconds']
    else: proceed = False
    if cost['proceed']!=proceed or (len(batches)>1 and not proceed): raise ValueError('cost stop rule violated')
    probabilities = {}
    for r in records:
        if r['status']!='ok': continue
        res = r['response']; side = res['state']['side']
        if res['winner'] is not None:
            p = [float(res['winner']==side),float(res['winner']==-side),float(res['winner']==0)]
        else:
            w,l,d = res['search_stages'][0]['values']['white_wld']; p = [w,l,d] if side==-1 else [l,w,d]
        if not all(math.isfinite(v) and 0<=v<=1 for v in p) or abs(sum(p)-1)>1e-6: raise ValueError('invalid WLD label')
        probabilities[r['request']['id']] = p
    max_error = 0.
    for row in analysis['labels64']:
        max_error = max(max_error,max(abs(a-b) for a,b in zip(row['side_wld'],probabilities[row['id']+'@64'])))
    for row in analysis['stability32_64']:
        a,b = probabilities[row['id']+'@32'],probabilities[row['id']+'@64']
        tv = sum(abs(a[i]-b[i]) for i in range(3))*.5
        max_error = max(max_error,abs(tv-row['total_variation']),abs(abs(a[0]-a[1]-b[0]+b[1])-row['utility_abs_change']))
    for row in analysis['branch_contrasts']:
        a,b = [probabilities[c+'@64'] for c in row['children']]
        values = [a[1]-a[0],b[1]-b[0]]
        max_error = max(max_error,abs(abs(values[0]-values[1])-row['abs_gap']),max(abs(x-y) for x,y in zip(values,row['mover_utilities'])))
    if max_error>1e-12: raise ValueError('independent label calculation differs')
    result = {'schema':'jungle-standard-teacher-verification-v1','analysis_sha256':sha256_file(base/'analysis.json'),
              'generation_turns':generation_turns,'candidate_history_turns':sampled_turns,
              'teacher_history_turns':teacher_turns,'pv_halfmoves':pv_count,'candidate_rows':len(ids),
              'labels64':len(analysis['labels64']),'status_counts':dict(Counter(r['status'] for r in records)),
              'max_label_math_error':max_error,'split_created':False,'new_training':False,'old_D_E_opened':False,
              'scope':'independent all-target replay, generation RNG/exhaustive optimum, native full moves/PVs and WLD/stability/contrast math; descriptive coverage is not statistical independence'}
    write_json(destination,result); return result
