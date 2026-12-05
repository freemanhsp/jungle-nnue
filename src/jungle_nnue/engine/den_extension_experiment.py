"""Frozen-weight, same-clock den extension diagnostics and new-opening ablation."""
from collections import Counter
from contextlib import nullcontext
import json
import math
import time

from ..data.supervision_study import committed_config
from ..data.development import sha256_file
from ..restart_matches import _binding, _write, inventory, summarize
from .context import observation
from .decision_verification import TerminalProof
from .evaluation import handcrafted
from .game import Game, position_hash
from .misty_match_experiment import binding, load_openings
from .native_misty import Misty, fen, parse_reply
from .optimized_search import ALGORITHM, DEN_ALGORITHM, search
from .rules import Move, Position, adjudicate
from .search import MATE
from .verification import digest, independent_outcome, independent_play, replay


def near_den(p):
    # Independent allocation audit: do not call the production predicate.
    return any(a and abs(i % 7-3) + abs(i // 7-(0 if a > 0 else 8)) <= 2
               for i, a in enumerate(p['board']))


def line_audit(p, s, model):
    depth = s['completed_depth']; extra = s['den_extension_plies']
    if depth < 1 or not s['pv'] or s['move'] != s['pv'][0]:
        raise ValueError('zero or partial root decision')
    leaf = p
    for i, move in enumerate(s['pv']):
        if i >= depth and (i >= depth+extra or not near_den(leaf)):
            raise ValueError('PV exceeds extension allowance or extends a quiet leaf')
        leaf = independent_play(leaf, move)
    end = independent_outcome(leaf); n = len(s['pv'])
    if n > depth+extra or s['pv_plies'] != n:
        raise ValueError('PV distance contract differs')
    if end:
        value = 0. if not end['winner'] else (MATE-n)*end['winner']*leaf['side']
    else:
        if n < depth or n < depth+extra and extra and near_den(leaf):
            raise ValueError('PV stops before required ordinary or extension search')
        position = Position.from_dict(leaf)
        if model is handcrafted:
            value = model(position)
        else:
            w, l, _ = model.predict(observation(position, check_terminal=False)); value = w-l
    error = abs(s['value'] - (-1)**n*value)
    if error > 1e-6:
        raise ValueError('portable variable-horizon PV score differs')
    return error


def audit_search(p, s, spec, portable, *, allow_uncompleted=False):
    limits = spec['limits']; extra = limits['den_extension_plies']; depth = s['completed_depth']
    if (s['algorithm'] != (DEN_ALGORITHM if extra else ALGORITHM)
            or s['den_extension_plies'] != extra or not 0 <= depth <= limits['max_depth']
            or not 0 <= s['evaluations'] <= s['nodes'] <= limits['max_nodes']
            or not math.isfinite(s['seconds']) or not 0 <= s['seconds'] <= limits['time_limit']+.2
            or s['tt_capacity'] != 50000 or s['tt_entries'] > 50000 or s['hint_entries'] > 50000
            or not s['use_ordering'] or s['max_reached_depth'] > limits['max_depth']+extra
            or not 0 <= s['extension_nodes'] <= s['nodes']
            or not 0 <= s['extension_triggers'] <= s['nodes']
            or not 0 <= s['extension_limit_leaves'] <= s['evaluations']):
        raise ValueError('saved algorithm or shared resource contract differs')
    if depth == 0:
        if (not allow_uncompleted or s['value'] is not None or s['iterations']
                or s['stop_reason'] not in ('time_budget', 'node_budget')
                or s['pv'] != [s['move']]):
            raise ValueError('uncompleted decision cannot be published')
        independent_play(p, s['move'])  # Legal fallback is recorded, never scored or played.
        return None
    if [r['depth'] for r in s['iterations']] != list(range(1, depth+1)):
        raise ValueError('iteration inventory differs')
    if any(s['iterations'][-1][k] != s[k] for k in ('move', 'value', 'pv')):
        raise ValueError('published incomplete iteration')
    error = 0.
    for row in s['iterations']:
        error = max(error, line_audit(p, {**s, **row, 'completed_depth':row['depth']}, portable))
    return error


def check_probe(root, cfg, ident):
    base = root/cfg['output']; result = json.loads((base/'probe.json').read_text())
    if not result['complete'] or any(result[k] != ident[k] for k in ('protocol_sha256', 'code_sha256', 'native_binary')):
        raise ValueError('require completed frozen probe')
    if sha256_file(base/'openings.json') != result['openings_sha256']:
        raise ValueError('frozen openings changed')
    return result


def probe(root, protocol, cfg):
    started = time.perf_counter(); deadline = started+cfg['probe_seconds']
    base = root/cfg['output']; base.mkdir(parents=True, exist_ok=True)
    if (base/'probe.json').exists() or (base/'probe-progress.json').exists():
        raise ValueError('preserve diagnostic attempt')
    native, evaluators, portable, ident = binding(root, protocol, cfg)
    previous = json.loads(_binding(root, cfg['diagnostic_source']).read_text())
    if not previous['complete'] or len(previous['cases']) != 10:
        raise ValueError('require ten saved hand-loss diagnostic states')
    for path in ('src/jungle_nnue/engine/rules.py', 'src/jungle_nnue/engine/search.py',
                 'src/jungle_nnue/engine/evaluation.py'):
        if previous['code_sha256'][path] != ident['code_sha256'][path]:
            raise ValueError('rule, old search or evaluation changed')
    openings = load_openings(root, cfg); _write(base/'openings.json', openings)
    rows = []; proofs = {}; reused = 0
    if cfg.get('probe_resume'):
        partial = json.loads(_binding(root, cfg['probe_resume']['progress']).read_text())
        previous_identity = json.loads(_binding(root, cfg['probe_resume']['identity']).read_text())
        for path in ident['code_sha256']:
            if path != 'src/jungle_nnue/engine/den_extension_experiment.py' and ident['code_sha256'][path] != previous_identity['code_sha256'][path]:
                raise ValueError('resume changed search or evaluator code')
        old_config = json.loads(_binding(root, cfg['probe_resume']['protocol']).read_text())
        if old_config['probe_settings'] != cfg['probe_settings']:
            raise ValueError('resume changed diagnostic conditions')
        rows = list(partial['rows']); reused = len(rows)
        for index, row in enumerate(rows):
            case = previous['cases'][index//len(cfg['probe_settings'])]
            setting = cfg['probe_settings'][index % len(cfg['probe_settings'])]
            if row['case'] != case['id'] or row['setting'] != setting:
                raise ValueError('resume is not an ordered diagnostic prefix')
            audit_search(case['position'], row['search'], setting, portable[setting['model']])
            for label, move in (('saved_move', case['source_search']['move']), ('chosen_move', row['search']['move'])):
                proofs[(case['id'], tuple(move))] = row[label]
    for case in previous['cases']:
        p = case['position']; position = Position.from_dict(p)
        if digest(p) != case['position_sha256']:
            raise ValueError('saved case identity differs')
        for setting in cfg['probe_settings']:
            if reused > 0:
                reused -= 1; continue
            if time.perf_counter()+setting['limits']['time_limit']+2 >= deadline:
                raise TimeoutError('diagnostic shared budget exhausted')
            model = setting['model']; s = search(position, evaluators[model], **setting['limits']).to_dict()
            try:
                error = audit_search(p, s, setting, portable[model], allow_uncompleted=True)
            except ValueError as exc:
                _write(base/'probe-failure.json', {**ident, 'case':case['id'], 'setting':setting,
                                                 'search':s, 'error':str(exc)})
                raise
            selected_proof = {}
            for label, move in (('saved_move', case['source_search']['move']), ('chosen_move', s['move'])):
                if label == 'chosen_move' and s['completed_depth'] == 0:
                    selected_proof[label] = None; continue
                key = (case['id'], tuple(move))
                if key not in proofs:
                    proof = TerminalProof(min(deadline, time.perf_counter()+cfg['proof_seconds']))
                    try:
                        forced = proof.can_force(independent_play(p, move), -p['side'], 3)
                    except ValueError as exc:
                        if str(exc) != 'independent verification time budget exceeded': raise
                        forced = None
                    proofs[key] = {'opponent_can_force_win_within_three_more_plies':forced, 'states':proof.states}
                selected_proof[label] = proofs[key]
            rows.append({'case':case['id'], 'setting':setting, 'search':s,
                         'pv_score_error':error, **selected_proof})
            _write(base/'probe-progress.json', {'complete':False, 'rows':rows,
                                               'seconds':time.perf_counter()-started})
        print(json.dumps({'case':case['id'], 'rows':len(rows), 'seconds':time.perf_counter()-started}), flush=True)
    # Native bridge and move-generator legality were already verified in the prior frozen ladder.
    # Require that full prior evidence, then exercise both fixed tiers on each new opening.
    prior = json.loads(_binding(root, cfg['native_verification']).read_text())
    if not prior['complete'] or prior['native_responses'] < 1:
        raise ValueError('require completed previous native protocol verification')
    native_rows = []
    with Misty(native, base/'probe-stderr.txt') as engine:
        for oi, opening in enumerate(openings['games']):
            p = Game.replay(opening['log']).position
            for tier, limits in cfg['tiers'].items():
                s = engine.choose(p, limits, deadline)
                if s['completed_depth'] != limits['depth'] and s['score_cp'] < 1000000-24:
                    raise ValueError('new opening native tier did not complete declared depth')
                native_rows.append({'opening_index':oi, 'tier':tier, 'position':p.to_dict(), 'search':s})
    result = {**ident, 'schema':cfg['schema'], 'complete':True, 'record_date':cfg['record_date'],
              'cases':previous['cases'], 'rows':rows, 'native_rows':native_rows,
              'openings_sha256':sha256_file(base/'openings.json'), 'seconds':time.perf_counter()-started,
              'reused_rows':len(partial['rows']) if cfg.get('probe_resume') else 0,
              'probe_resume':cfg.get('probe_resume'),
              'teacher_calls':0, 'training_steps':0}
    if result['seconds'] > cfg['probe_seconds']: raise TimeoutError('probe budget exceeded')
    _write(base/'probe.json', result); return result


def matches(root, protocol, cfg):
    base = root/cfg['output']
    if (base/'matches.json').exists() or (base/'match-progress.json').exists():
        raise ValueError('preserve existing match batch')
    native, evaluators, portable, ident = binding(root, protocol, cfg); check_probe(root, cfg, ident)
    openings = json.loads((base/'openings.json').read_text())
    started = time.perf_counter(); deadline = started+cfg['match_seconds']; used = 0; items = []; stop = None
    # Interleave comparisons by opening rather than consume the budget on one pair first.
    schedule = sorted(inventory(cfg), key=lambda a:(a['opening_index'], a['id'].split('-')[0], a['swap']))
    for assignment in schedule:
        game = Game.replay(openings['games'][assignment['opening_index']]['log']); turns = []; failure = None
        path = base/(assignment['id']+'.json'); stderr = base/(assignment['id']+'-stderr.txt')
        has_native = any(p in cfg['tiers'] for p in assignment['pair'])
        with (Misty(native, stderr) if has_native else nullcontext(None)) as engine:
            while adjudicate(game.position) is None:
                if time.perf_counter()+3 >= deadline or (base/'STOP').exists():
                    stop = 'batch_time' if not (base/'STOP').exists() else 'external_stop'; break
                if used+2000001 > cfg['max_nodes']:
                    stop = 'batch_nodes'; break
                p = game.position; player = assignment['black'] if p.side == 1 else assignment['white']; s = None
                try:
                    if player in cfg['tiers']:
                        limits = cfg['tiers'][player]; s = engine.choose(p, limits, deadline); kind = 'native_misty'
                    else:
                        limits = cfg['players'][player]['limits']; kind = 'optimized'
                        s = search(p, evaluators[cfg['players'][player]['model']], **limits).to_dict()
                    used += s['nodes']
                    if kind != 'native_misty' and s['completed_depth'] < 1:
                        raise ValueError('student failed to complete first iteration')
                    expected = independent_play(p.to_dict(), s['move'])
                    turns.append({'ply_before':p.ply, 'player':player, 'position_sha256':position_hash(p),
                                  'limits':limits, 'kind':kind, 'search':s})
                    game.push(Move(*s['move']))
                    if game.position.to_dict() != expected: raise ValueError('independent transition differs')
                except (ValueError, OSError, TimeoutError) as exc:
                    if s is None and engine is not None:
                        reported = []
                        for line in getattr(engine, 'latest', {}).get('response_lines', []):
                            words = line.split()
                            if 'nodes' in words: reported.append(int(words[words.index('nodes')+1]))
                        used += max([0, *reported])
                    stop = ('uncompleted_iteration' if str(exc) == 'student failed to complete first iteration'
                            else 'correctness_or_protocol_failure')
                    failure = {'type':type(exc).__name__, 'message':str(exc), 'position':p.to_dict(),
                               'player':player, 'rejected_search':s or getattr(engine, 'latest', None)}; break
                if len(turns) % 20 == 0:
                    _write(path, {**assignment, 'complete':False, 'log':game.to_dict(), 'turns':turns})
                    _write(base/'match-progress.json', {'complete':False, 'games':items, 'active':assignment['id'],
                                                       'active_plies':len(turns), 'nodes':used, 'seconds':time.perf_counter()-started})
            record = {**assignment, 'complete':adjudicate(game.position) is not None, 'log':game.to_dict(),
                      'turns':turns, 'result':game.to_dict()['result'], 'failure':failure}
        _write(path, record)
        item = {**assignment, 'complete':record['complete'], 'result':record['result'], 'turns':len(turns),
                'path':path.relative_to(root).as_posix(), 'sha256':sha256_file(path)}
        if has_native:
            item.update(stderr_path=stderr.relative_to(root).as_posix(), stderr_sha256=sha256_file(stderr))
        items.append(item)
        _write(base/'match-progress.json', {'complete':False, 'games':items, 'nodes':used, 'seconds':time.perf_counter()-started})
        print(json.dumps({'finished_game':assignment['id'], 'complete':item['complete'], 'result':item['result'],
                          'games':len(items), 'seconds':time.perf_counter()-started}), flush=True)
        if not item['complete']: break
        if sum(p.stat().st_size for p in base.iterdir() if p.is_file()) > cfg['artifact_bytes']:
            stop = 'artifact_budget'; break
    result = {**ident, 'schema':cfg['schema'], 'record_date':cfg['record_date'], 'protocol':cfg,
              'complete':len(items) == len(schedule) and all(g['complete'] for g in items),
              'expected_games':len(schedule), 'games':items, 'stop_reason':stop,
              'nodes':used, 'seconds':time.perf_counter()-started, 'summary':summarize(items, cfg['pairs']),
              'openings_sha256':sha256_file(base/'openings.json'), 'teacher_calls':0, 'training_steps':0}
    _write(base/'matches.json', result); return result


def verify(root, protocol, cfg):
    base = root/cfg['output']
    if (base/'verification.json').exists(): raise ValueError('preserve prior verification')
    native, evaluators, portable, ident = binding(root, protocol, cfg); preflight = check_probe(root, cfg, ident)
    result = json.loads((base/'matches.json').read_text()); started = time.perf_counter(); deadline = started+cfg['verification_seconds']
    if any(result[k] != ident[k] for k in ('protocol_sha256', 'code_sha256', 'native_binary')):
        raise ValueError('verification code or protocol changed')
    openings = json.loads((base/'openings.json').read_text())
    # Reconstruct deterministic metadata rejection against previous complete games.
    if load_openings(root, cfg) != openings: raise ValueError('new opening recipe or isolation differs')
    cases = {c['id']:c for c in preflight['cases']}; error = 0.
    for row in preflight['rows']:
        s = row['search']; spec = row['setting']
        row_error = audit_search(cases[row['case']]['position'], s, spec, portable[spec['model']], allow_uncompleted=True)
        if row_error is not None: error = max(error, row_error)
    for row in preflight['native_rows']:
        parsed = parse_reply(row['search']['response_lines'], Position.from_dict(row['position']), cfg['tiers'][row['tier']])
        if any(parsed[k] != row['search'][k] for k in parsed): raise ValueError('saved native probe differs')
    if (base/'probe-stderr.txt').stat().st_size: raise ValueError('native probe stderr is not empty')
    expected = sorted(inventory(cfg), key=lambda a:(a['opening_index'], a['id'].split('-')[0], a['swap']))
    nodes = moves = pv_plies = terminal_proofs = rejected_nodes = 0; stats = {}; games_detail = []
    for index, item in enumerate(result['games']):
        if any(item[k] != expected[index][k] for k in expected[index]): raise ValueError('ordered schedule differs')
        record = json.loads(_binding(root, item).read_text()); states = replay(record['log'])
        prefix = openings['games'][item['opening_index']]['log']; offset = len(prefix['moves'])
        if (record['log']['initial'] != prefix['initial'] or record['log']['moves'][:offset] != prefix['moves']
                or states[offset] != prefix['final'] or len(record['turns']) != len(states)-offset-1
                or len(record['turns']) != item['turns'] or record['complete'] != item['complete']
                or record['result'] != item['result'] or record['complete'] != (independent_outcome(states[-1]) is not None)):
            raise ValueError('game opening, completion or length differs')
        captures = Counter()
        for state_index, turn in enumerate(record['turns'], offset):
            if time.perf_counter() >= deadline: raise TimeoutError('verification budget exceeded')
            p = states[state_index]; player = item['black'] if p['side'] == 1 else item['white']; s = turn['search']
            if (turn['player'] != player or turn['ply_before'] != p['ply'] or turn['position_sha256'] != digest(p)
                    or s['move'] != record['log']['moves'][state_index]['move']):
                raise ValueError('actual state or chosen move differs')
            if player in cfg['tiers']:
                limits = cfg['tiers'][player]; parsed = parse_reply(s['response_lines'], Position.from_dict(p), limits)
                if any(parsed[k] != s[k] for k in parsed) or turn['limits'] != limits or turn['kind'] != 'native_misty':
                    raise ValueError('native saved response or limits differ')
                go = f"go depth {limits['depth']} movetime {limits['movetime']} nodes {limits['nodes']} noise 0 seed 1729"
                if s['request_fen'] != fen(Position.from_dict(p)) or s['request_go'] != go or s['reps_supplied']:
                    raise ValueError('native saved request differs')
                if s['seconds'] > 2.05 or s['reported_milliseconds'] > s['seconds']*1000+2:
                    raise ValueError('native transport time bound differs')
            else:
                spec = cfg['players'][player]
                if turn['limits'] != spec['limits'] or turn['kind'] != 'optimized': raise ValueError('student config differs')
                error = max(error, audit_search(p, s, spec, portable[spec['model']])); pv_plies += len(s['pv'])
                if abs(s['value']) > MATE/2:
                    horizon = round(MATE-abs(s['value']))
                    proof = TerminalProof(min(deadline, time.perf_counter()+3))
                    if not proof.can_force(p, p['side'] if s['value'] > 0 else -p['side'], horizon):
                        raise ValueError('independent terminal proof does not support search score')
                    terminal_proofs += 1
            if p['board'][s['move'][1]]: captures[player] += 1
            b = stats.setdefault(player, {'moves':0, 'nodes':0, 'seconds':0., 'depths':Counter(), 'pv_lengths':Counter(),
                                          'extension_nodes':0, 'extension_triggers':0, 'extension_limit_leaves':0,
                                          'max_seconds':0.})
            b['moves'] += 1; b['nodes'] += s['nodes']; b['seconds'] += s['seconds']
            b['depths'][s['completed_depth']] += 1; b['pv_lengths'][len(s['pv'])] += 1
            b['max_seconds'] = max(b['max_seconds'], s['seconds'])
            for k in ('extension_nodes', 'extension_triggers', 'extension_limit_leaves'): b[k] += s.get(k, 0)
            nodes += s['nodes']; moves += 1
        if 'stderr_path' in item:
            if sha256_file(root/item['stderr_path']) != item['stderr_sha256'] or (root/item['stderr_path']).stat().st_size:
                raise ValueError('native stderr changed or was not empty')
        if record.get('failure'):
            failed = record['failure']; player = failed['player']; s = failed['rejected_search']
            if (failed['position'] != states[-1] or player not in cfg['players']
                    or result['stop_reason'] != 'uncompleted_iteration' or s['completed_depth'] != 0):
                raise ValueError('unsupported rejected decision requires separate audit')
            audit_search(states[-1], s, cfg['players'][player], portable[cfg['players'][player]['model']],
                         allow_uncompleted=True)
            rejected_nodes += s['nodes']; nodes += s['nodes']
        games_detail.append({'id':item['id'], 'result':item['result'], 'captures':dict(captures),
                             'remaining_black':sum(a > 0 for a in states[-1]['board']),
                             'remaining_white':sum(a < 0 for a in states[-1]['board'])})
    complete = len(result['games']) == len(expected) and all(g['complete'] for g in result['games'])
    if (complete != result['complete'] or nodes != result['nodes'] or nodes > cfg['max_nodes']
            or result['seconds'] > cfg['match_seconds'] or summarize(result['games'], cfg['pairs']) != result['summary']):
        raise ValueError('aggregate scope, budget or arithmetic differs')
    value = {'schema':cfg['schema']+'-verification', 'record_date':cfg['record_date'],
             'complete':complete, 'saved_records_verified':True, 'result_sha256':sha256_file(base/'matches.json'),
             'probe_rows':len(preflight['rows']), 'games':len(result['games']), 'played_moves':moves,
             'student_pv_plies':pv_plies, 'terminal_proofs':terminal_proofs, 'nodes':nodes,
             'rejected_nodes':rejected_nodes,
             'max_portable_pv_error':error, 'stats':stats, 'games_detail':games_detail,
             'summary':result['summary'], 'seconds':time.perf_counter()-started}
    _write(base/'verification.json', value); return value


def run(root, protocol, phase):
    cfg = committed_config(root, protocol)
    if cfg['schema'] != 'jungle-den-extension-v1' or cfg['opening_count'] != 4 or cfg['opening_plies'] != 16:
        raise ValueError('unexpected den experiment protocol')
    return {'probe':probe, 'matches':matches, 'verify':verify}[phase](root, protocol, cfg)
