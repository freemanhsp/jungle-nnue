"""Frozen search ablations and independent-opening, non-teacher matches."""
from collections import Counter
import json
import math
from pathlib import Path
import platform
import subprocess
import time

from ..capacity_restart_matches import WideF1Evaluator
from ..data.development import sha256_file
from ..data.supervision_study import committed_config
from ..dandelion_matches import models
from ..inference import CPUModel
from ..restart_matches import _binding, _write, _family, make_openings, summarize
from .context import observation
from .decision_verification import TerminalProof
from .game import Game, position_hash
from .evaluation import handcrafted
from .optimized_search import ALGORITHM, search as optimized
from .rules import Position, adjudicate, legal_moves
from .search import MATE, search as legacy
from .verification import digest, independent_moves, independent_outcome, independent_play, replay


def identity(root, protocol):
    return {'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
            'protocol_sha256': sha256_file(protocol),
            'code_sha256': {p.relative_to(root).as_posix(): sha256_file(p)
                            for p in sorted((root/'src/jungle_nnue').rglob('*.py'))},
            'python': platform.python_version(), 'platform': platform.platform()}


def load(root, cfg):
    mc = json.loads(_binding(root, cfg['match_protocol']).read_text())
    evaluators, portable = models(root, mc)
    small_cfg = json.loads(_binding(root, cfg['small_protocol']).read_text())
    item = small_cfg['players']['F1-H64-R10']
    trials = json.loads(_binding(root, small_cfg['training_result']).read_text())['trials']
    matches = [t for t in trials if t['path'] == item['path']]
    if len(matches) != 1 or any(matches[0][k] != item[k] for k in ('sha256', 'binding', 'spec')):
        raise ValueError('small F1 is not a frozen selected model')
    doc = json.loads(_binding(root, item).read_text())
    evaluators['small-F1'] = WideF1Evaluator(doc, item['spec'], item['binding'])
    portable['small-F1'] = CPUModel(doc)
    evaluators['handcrafted'] = portable['handcrafted'] = handcrafted
    return evaluators, portable


def line_audit(p, s, model):
    if s['completed_depth'] < 1 or s['move'] != s['pv'][0]:
        raise ValueError('cannot publish a zero/partial root iteration')
    leaf = p
    for move in s['pv']:
        leaf = independent_play(leaf, move)
    end = independent_outcome(leaf); n = len(s['pv'])
    if end:
        value = 0. if not end['winner'] else (MATE-n)*end['winner']*leaf['side']
    else:
        if n != s['completed_depth']:
            raise ValueError('nonterminal PV is shorter than completed depth')
        position = Position.from_dict(leaf)
        if model is handcrafted:
            value = model(position)
        else:
            w, l, _ = model.predict(observation(position, check_terminal=False)); value = w-l
    error = abs(s['value'] - (-1)**n*value)
    if error > 1e-6:
        raise ValueError('portable PV score differs')
    return error


def run_probe(root, protocol, cfg):
    started = time.perf_counter(); deadline = started+cfg['probe_seconds']
    base = root/cfg['output']; base.mkdir(parents=True, exist_ok=True)
    target = base/'probe.json'
    if target.exists():
        raise ValueError('preserve existing probe')
    previous = json.loads(_binding(root, cfg['previous_probe']).read_text())
    if not previous['complete'] or len(previous['rows']) != 54:
        raise ValueError('require previous completed diagnostic')
    for path in ('src/jungle_nnue/engine/search.py', 'src/jungle_nnue/engine/rules.py'):
        if sha256_file(root/path) != previous['code_sha256'][path]:
            raise ValueError('legacy search or rules changed')
    evaluators, portable = load(root, cfg); rows = []; proof_cache = {}
    for case in previous['cases']:
        p = case['position']; player = case['player']; position = Position.from_dict(p)
        old = next(r['search'] for r in previous['rows'] if r['case']==case['id'] and r['setting']=='depth4')
        variants = [('pv-only', 4, 5., 0, True), ('tt-only', 4, 5., 50000, False),
                    ('pv-tt', 4, 5., 50000, True),
                    *[(f'time{t:g}', 64, t, 50000, True) for t in cfg['probe_times']]]
        for label, depth, seconds, capacity, ordering in variants:
            if time.perf_counter()+seconds+3 >= deadline:
                raise TimeoutError('probe deadline exceeded')
            s = optimized(position, evaluators[player], max_depth=depth, max_nodes=2000000,
                          time_limit=seconds, tt_capacity=capacity, use_ordering=ordering,
                          stop_on_forced_loss=depth==64).to_dict()
            error = line_audit(p, s, portable[player])
            if depth == 4 and (s['completed_depth'] != 4 or abs(s['value']-old['value']) > 1e-12):
                raise ValueError('complete depth4 changed legacy minimax value')
            key = (case['position_sha256'], tuple(s['move']))
            if key not in proof_cache:
                proof = TerminalProof(min(deadline, time.perf_counter()+2))
                try:
                    forced = proof.can_force(independent_play(p, s['move']), -p['side'], 3)
                except ValueError as exc:
                    if str(exc) != 'independent verification time budget exceeded': raise
                    forced = None
                proof_cache[key] = forced
            rows.append({'case': case['id'], 'kind': case['kind'], 'player': player, 'setting': label,
                         'limits': {'max_depth': depth, 'time_limit': seconds, 'max_nodes': 2000000,
                                    'tt_capacity': capacity, 'use_ordering': ordering, 'stop_on_forced_loss': depth==64},
                         'search': s, 'pv_score_error': error,
                         'chosen_allows_forced_loss_within_four_plies': proof_cache[key]})
        _write(base/'probe-progress.json', {'complete': False, 'rows': rows, 'seconds': time.perf_counter()-started})
        print(json.dumps({'probe_case': case['id'], 'rows': len(rows), 'seconds': time.perf_counter()-started}), flush=True)
    result = {**identity(root, protocol), 'schema': 'jungle-search-optimization-probe-v1',
              'record_date': cfg['record_date'], 'previous_probe': cfg['previous_probe'],
              'cases': previous['cases'], 'rows': rows, 'complete': len(rows)==63,
              'seconds': time.perf_counter()-started, 'teacher_calls': 0, 'training_steps': 0}
    _write(target, result); return result


def assignments(cfg):
    return [{'id': f'pair{pi}-opening{oi}-swap{swap}', 'pair': pair, 'opening_index': oi,
             'swap': swap, 'black': pair[swap], 'white': pair[1-swap]}
            for oi in range(cfg['opening_count']) for pi, pair in enumerate(cfg['pairs']) for swap in (0, 1)]


def selected_limits(cfg, player):
    kind = cfg['players'][player]['search']
    if kind == 'legacy':
        return {'max_depth': 2, 'max_nodes': 250000, 'time_limit': 10}
    return {'max_depth': 64, 'max_nodes': 2000000, 'time_limit': cfg['match_time']}


def run_matches(root, protocol, cfg):
    base = root/cfg['output']; base.mkdir(parents=True, exist_ok=True)
    target = base/'matches.json'
    if target.exists():
        raise ValueError('preserve existing match batch')
    probe = json.loads((base/'probe.json').read_text())
    ident = identity(root, protocol)
    if not probe['complete'] or any(probe[k] != ident[k] for k in ('protocol_sha256','code_sha256')):
        raise ValueError('require successful probe with frozen code/protocol')
    evaluators, portable = load(root, cfg)
    started = time.perf_counter(); deadline = started+cfg['match_seconds']
    forbidden = set()
    old = json.loads(_binding(root, cfg['match_result']).read_text())
    for item in old['games']:
        game = json.loads(_binding(root, item).read_text())
        verified_game = Game.replay(game['log'])
        forbidden.update(_family(p) for p in verified_game.positions[9:])
    openings = make_openings(cfg, forbidden)
    _write(base/'openings.json', openings)
    schedule = assignments(cfg); completed = []; used_nodes = 0; stop_reason = None
    for assignment in schedule:
        game = Game.replay(openings['games'][assignment['opening_index']]['log'])
        turns = []; rejected = None
        while adjudicate(game.position) is None:
            if (base/'STOP').exists() or time.perf_counter()+12 >= deadline:
                stop_reason = 'external_stop' if (base/'STOP').exists() else 'batch_time'; break
            p = game.position; player = assignment['black'] if p.side==1 else assignment['white']
            limits = selected_limits(cfg, player)
            if used_nodes+limits['max_nodes'] > cfg['max_nodes']:
                stop_reason='batch_nodes'; break
            spec = cfg['players'][player]; model = evaluators[spec['model']]
            fn = legacy if spec['search']=='legacy' else optimized
            s = fn(p, model, **limits).to_dict(); used_nodes += s['nodes']
            if s['completed_depth'] < 1 or spec['search']=='legacy' and s['completed_depth'] != 2 and s['stop_reason']!='proven_win':
                rejected = s; stop_reason='incomplete_root'; break
            # One independent real transition per played move, no native teacher.
            expected = independent_play(p.to_dict(), s['move'])
            move = next(m for m in legal_moves(p) if m.to_list()==s['move'])
            turns.append({'ply_before': p.ply, 'player': player, 'position_sha256': position_hash(p),
                          'limits': limits, 'algorithm': 'legacy_iterative_alpha_beta_v1' if spec['search']=='legacy' else ALGORITHM,
                          'search': s})
            game.push(move)
            if game.position.to_dict() != expected:
                raise ValueError('independent match transition differs')
            if len(turns)%50==0:
                _write(base/(assignment['id']+'.json'), {**assignment, 'complete': False, 'turns': turns, 'log': game.to_dict()})
                print(json.dumps({'game': assignment['id'], 'plies': len(turns), 'seconds': time.perf_counter()-started}), flush=True)
        record = {**assignment, 'complete': adjudicate(game.position) is not None,
                  'result': game.to_dict()['result'], 'turns': turns, 'log': game.to_dict(), 'rejected_search': rejected}
        path = base/(assignment['id']+'.json'); _write(path, record)
        item = {**assignment, 'complete': record['complete'], 'result': record['result'], 'turns': len(turns),
                'path': path.relative_to(root).as_posix(), 'sha256': sha256_file(path)}
        completed.append(item)
        _write(base/'match-progress.json', {'games': completed, 'used_nodes': used_nodes, 'seconds': time.perf_counter()-started})
        print(json.dumps({'finished_game': assignment['id'], 'complete':record['complete'],
                          'result':record['result'], 'seconds':time.perf_counter()-started}), flush=True)
        if not record['complete']: break
        if sum(p.stat().st_size for p in base.glob('*.json')) > cfg['artifact_bytes']:
            stop_reason='artifact_budget'; break
    result = {**ident, 'schema':'jungle-search-optimization-matches-v1','record_date':cfg['record_date'],
              'protocol':cfg, 'games':completed, 'expected_games':len(schedule),
              'complete':len(completed)==len(schedule) and all(g['complete'] for g in completed),
              'stop_reason':stop_reason, 'seconds':time.perf_counter()-started, 'nodes':used_nodes,
              'openings_sha256':sha256_file(base/'openings.json'),
              'summary':summarize(completed,cfg['pairs']), 'teacher_calls':0,'training_steps':0}
    _write(target,result); return result


def verify(root, protocol, cfg):
    base=root/cfg['output']; target=base/'verification.json'
    if target.exists(): raise ValueError('preserve existing verification')
    result=json.loads((base/'matches.json').read_text()); ident=identity(root,protocol)
    if any(result[k]!=ident[k] for k in ('protocol_sha256','code_sha256')):
        raise ValueError('verification code/protocol changed')
    openings=json.loads((base/'openings.json').read_text())
    if sha256_file(base/'openings.json')!=result['openings_sha256']:
        raise ValueError('opening bytes changed')
    expected=assignments(cfg)
    if len(result['games'])>len(expected): raise ValueError('extra scheduled games')
    evaluators, portable=load(root,cfg); started=time.perf_counter(); deadline=started+cfg['verification_seconds']
    moves=pvs=proofs=0; error=0.; stats={}; material={}; game_stats=[]
    for index,item in enumerate(result['games']):
        if any(item[k]!=expected[index][k] for k in expected[index]): raise ValueError('schedule not an ordered prefix')
        game=json.loads(_binding(root,item).read_text()); states=replay(game['log'])
        prefix=openings['games'][item['opening_index']]['log']
        if (game['log']['initial']!=prefix['initial'] or game['log']['moves'][:16]!=prefix['moves']
                or states[16]!=prefix['final'] or len(game['turns'])!=len(states)-17
                or item['turns']!=len(game['turns']) or game['result']!=item['result']
                or game['complete']!=item['complete']):
            raise ValueError('game opening/turn/result scope differs')
        capture_events=Counter()
        for i,turn in enumerate(game['turns'],16):
            if time.perf_counter()>=deadline: raise TimeoutError('verification budget exceeded')
            p=states[i]; player=item['black'] if p['side']==1 else item['white']
            spec=cfg['players'][player]; s=turn['search']; limits=selected_limits(cfg,player)
            if (turn['player']!=player or turn['ply_before']!=p['ply'] or turn['position_sha256']!=digest(p)
                    or turn['limits']!=limits or s['move']!=game['log']['moves'][i]['move']
                    or s['nodes']>limits['max_nodes'] or s['seconds']>limits['time_limit']+.05
                    or not 1<=s['completed_depth']<=limits['max_depth']):
                raise ValueError('played decision/limits differ')
            error=max(error,line_audit(p,s,portable[spec['model']]))
            if spec['search']=='optimized':
                if s['algorithm']!=ALGORITHM or turn['algorithm']!=ALGORITHM:
                    raise ValueError('algorithm identity differs')
                iterations=s['iterations']
                if [r['depth'] for r in iterations]!=list(range(1,s['completed_depth']+1)):
                    raise ValueError('completed iteration inventory differs')
                if any(iterations[-1][k]!=s[k] for k in ('move','value','pv')):
                    raise ValueError('played partial iteration')
                if s['tt_entries']>50000 or s['hint_entries']>50000:
                    raise ValueError('table capacity exceeded')
            elif turn['algorithm']!='legacy_iterative_alpha_beta_v1' or s['completed_depth']!=2 and s['stop_reason']!='proven_win':
                raise ValueError('legacy depth contract differs')
            if abs(s['value'])>MATE/2:
                proof=TerminalProof(min(deadline,time.perf_counter()+3))
                attacker=p['side'] if s['value']>0 else -p['side']
                if not proof.can_force(p,attacker,s['completed_depth']):
                    raise ValueError('independent terminal proof does not support score')
                proofs+=1
            if p['board'][s['move'][1]]:
                capture_events[player]+=1
            bucket=stats.setdefault(player,{'moves':0,'nodes':0,'evaluations':0,'seconds':0.,'depths':Counter(),
                                           'tt_hits':0,'tt_cutoffs':0,'max_seconds':0.})
            bucket['moves']+=1; bucket['nodes']+=s['nodes']; bucket['evaluations']+=s['evaluations']
            bucket['seconds']+=s['seconds']; bucket['max_seconds']=max(bucket['max_seconds'],s['seconds'])
            bucket['depths'][s['completed_depth']]+=1; bucket['tt_hits']+=s.get('tt_hits',0); bucket['tt_cutoffs']+=s.get('tt_cutoffs',0)
            moves+=1; pvs+=len(s['pv'])
        for player,n in capture_events.items(): material[player]=material.get(player,0)+n
        if game['complete']:
            game_stats.append({'id':item['id'],'result':item['result'],'captures':dict(capture_events),
                               'remaining_black':sum(v>0 for v in states[-1]['board']),
                               'remaining_white':sum(v<0 for v in states[-1]['board'])})
    full=len(result['games'])==len(expected) and all(g['complete'] for g in result['games'])
    if full!=result['complete'] or summarize(result['games'],cfg['pairs'])!=result['summary']:
        raise ValueError('aggregate scope/statistics differ')
    if not full and (not result['stop_reason'] or any(not g['complete'] for g in result['games'][:-1])):
        raise ValueError('incomplete batch scope not explicit')
    verified={'schema':'jungle-search-optimization-verification-v1','record_date':cfg['record_date'],
              'result_sha256':sha256_file(base/'matches.json'),'complete':full,'verified_saved_records':True,
              'games':len(game_stats),'played_moves':moves,'pv_plies':pvs,'terminal_proofs':proofs,
              'max_portable_pv_error':error,'search_stats':stats,'captures':material,'games_detail':game_stats,
              'summary':result['summary'],'seconds':time.perf_counter()-started}
    _write(target,verified); return verified


def run(root, protocol, phase):
    cfg=committed_config(root,protocol)
    if (cfg['schema']!='jungle-search-optimization-v1' or cfg['opening_count']!=4 or cfg['opening_plies']!=16
            or cfg['match_time']!=.1 or cfg['probe_times']!=[.1,.5,1.,3.]
            or cfg['probe_seconds']!=180 or cfg['match_seconds']!=1200 or cfg['verification_seconds']!=300):
        raise ValueError('unexpected bounded experiment protocol')
    return {'probe':run_probe,'matches':run_matches,'verify':verify}[phase](root,protocol,cfg)
