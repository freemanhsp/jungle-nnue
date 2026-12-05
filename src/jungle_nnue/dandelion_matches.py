"""Frozen students versus native Dandelion, with saved histories and bounded resume."""
from collections import Counter
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import subprocess
import time

from .capacity_restart_matches import WideF1Evaluator
from .data.development import sha256_file
from .data.supervision_study import committed_config
from .data.teacher_session import TeacherSession
from .engine.context import observation
from .engine.decision_verification import TerminalProof
from .engine.depth_match import deep_accepted
from .engine.depth_match_verification import audit_turn
from .engine.game import Game, position_hash
from .engine.rules import Move
from .engine.search import search
from .engine.teacher_v2 import audit as audit_teacher
from .engine.verification import replay, independent_outcome
from .inference import CPUModel
from .leaf_transfer_matches import FastEvaluator
from .pikafish_transfer.inference import TransferCPU
from .restart_matches import _binding, _path, _write, _family, make_openings
from .data.katago_v201 import board_family

TEACHER = 'Dandelion'
SCHEMA = 'jungle-dandelion-matches-v1'


def inventory(cfg):
    # Round robin keeps both architectures/seeds represented if the budget expires.
    rows = []
    for oi in range(cfg['opening_count']):
        for seed in cfg['seeds']:
            for condition in cfg['conditions']:
                student = f'{condition}-seed{seed}'
                for swap in (0, 1):
                    pair = [student, TEACHER]
                    rows.append({'id': f'{student}-opening{oi}-swap{swap}', 'student': student,
                        'condition': condition, 'seed': seed, 'opening_index': oi, 'swap': swap,
                        'black': pair[swap], 'white': pair[1-swap]})
    return rows


def request_for(log, identifier, visits):
    return {'id': identifier, 'initial': log['initial'],
            'moves': [r['move'] for r in log['moves']], 'mode': 'recommend', 'visits': visits}


def result_for(log, resignation):
    if resignation is None:
        return log['result']
    if log['result'] is not None or resignation['side'] != log['final']['side']:
        raise ValueError('resignation must occur on a nonterminal current turn')
    return {'winner': -resignation['side'], 'reason': 'teacher_resignation'}


def summary(items):
    groups = {}
    for field in ('condition', 'student'):
        for name in sorted({r[field] for r in items}):
            rows = [r for r in items if r[field] == name and r['complete']]
            scores = [.5 if r['result']['winner'] == 0 else float(
                (r['black'] if r['result']['winner'] == 1 else r['white']) == r['student']) for r in rows]
            groups[name] = {'games': len(rows), 'wins': scores.count(1.), 'draws': scores.count(.5),
                'losses': scores.count(0.), 'score_fraction': sum(scores)/len(scores) if scores else None,
                'terminal_reasons': dict(Counter(r['result']['reason'] for r in rows))}
    return groups


def models(root, cfg):
    training = json.loads(_binding(root, cfg['training_result']).read_text())
    loaded = {}; portable = {}
    for name, item in cfg['players'].items():
        b = item['binding']
        trials = [r for r in training['trials'] if r['condition'] == b['condition'] and r['seed'] == b['seed']]
        if (len(trials) != 1 or any(trials[0][k] != item[k] for k in ('path', 'sha256', 'spec', 'binding'))
                or trials[0]['selected_step'] != b['step'] or name != f"{b['condition']}-seed{b['seed']}"):
            raise ValueError('model must be the previously selected frozen trial')
        doc = json.loads(_binding(root, item).read_text())
        f1 = item['spec']['kind'] == 'f1'
        loaded[name] = (WideF1Evaluator if f1 else FastEvaluator)(doc, item['spec'], b)
        portable[name] = (CPUModel if f1 else TransferCPU)(doc)
    return loaded, portable


def recover_responses(base):
    """Recover an answered request saved by transport before the atomic move checkpoint."""
    for folder in sorted((base / 'transport').glob('session-*')):
        requests = {}
        for filename, is_response in (('requests.jsonl', False), ('responses.jsonl', True)):
            path = folder / filename
            if not path.exists():
                continue
            with path.open() as stream:
                for line in stream:
                    if not line.endswith('\n'):
                        break  # Only a crash-torn final line can be ignored.
                    obj = json.loads(line)
                    if not is_response:
                        requests[obj['id']] = obj
                    elif obj.get('status') == 'ok':
                        req = requests[obj['id']]; dest = base / 'responses' / (req['id'] + '.json')
                        if dest.exists():
                            saved = json.loads(dest.read_text())
                            if saved['request'] != req or saved['response'] != obj:
                                raise ValueError('saved transport/cache disagreement')
                        else:
                            audit_teacher(req, obj, independent=True)
                            _write(dest, {'request': req, 'response': obj, 'wall_seconds': None,
                                          'recovered_transport': folder.name})


def cached_answer(base, request):
    path = base / 'responses' / (request['id'] + '.json')
    if not path.exists():
        return None
    item = json.loads(path.read_text())
    if item['request'] != request:
        raise ValueError('cached recommendation has a different complete history')
    audit_teacher(request, item['response'], independent=True)
    return item


def audit_game(root, record, opening, assignment, cfg, evaluators, deadline=math.inf):
    if any(record[k] != v for k, v in assignment.items()):
        raise ValueError('game assignment changed')
    states = replay(record['log']); offset = len(opening['moves'])
    if (record['log']['initial'] != opening['initial'] or record['log']['moves'][:offset] != opening['moves']
            or states[offset] != opening['final'] or len(record['turns']) != len(states)-offset-1):
        raise ValueError('opening or played turn boundaries changed')
    counts = Counter(); proof = TerminalProof(deadline)
    for i, turn in enumerate(record['turns']):
        p = states[offset+i]; move = record['log']['moves'][offset+i]['move']
        who = assignment['black'] if p['side'] == 1 else assignment['white']
        if who == TEACHER:
            saved = json.loads(_binding(root, turn['answer']).read_text())
            expected = request_for({**record['log'], 'moves': record['log']['moves'][:offset+i]},
                                   assignment['id'] + f"-ply{p['ply']}", cfg['teacher_visits'])
            if saved['request'] != expected or saved['response']['chosen_move'] != move:
                raise ValueError('teacher answer/move/history changed')
            verified = audit_teacher(expected, saved['response'], independent=True)
            counts['teacher_pv_halfmoves'] += verified['pv_halfmoves_audited']
            counts['teacher_turns'] += 1
        else:
            if not deep_accepted(turn['search'], cfg['search']['max_depth']):
                raise ValueError('incomplete student depth was played')
            checked = audit_turn(p, turn, who, 'common', cfg['search'], evaluators[who], proof, move)
            counts['student_turns'] += 1; counts['student_pv_moves'] += checked['pv_moves']
            counts['terminal_proofs'] += checked['terminal_proofs']
    resignation = record['resignation']
    if resignation:
        p = states[-1]; who = assignment['black'] if p['side'] == 1 else assignment['white']
        saved = json.loads(_binding(root, resignation['answer']).read_text())
        req = request_for(record['log'], assignment['id'] + f"-ply{p['ply']}", cfg['teacher_visits'])
        if (who != TEACHER or resignation['side'] != p['side'] or saved['request'] != req
                or saved['response']['action']['kind'] != 'surrender'):
            raise ValueError('unverified resignation')
        audit_teacher(req, saved['response'], independent=True); counts['resignations'] += 1
    result = result_for(record['log'], resignation)
    if (record['complete'] != (result is not None) or record['result'] != result
            or independent_outcome(states[-1]) != record['log']['result']):
        raise ValueError('completion/result differs from independent rules')
    return dict(counts)


def run(root, protocol):
    root = Path(root); protocol = _path(root, str(protocol))
    cfg = committed_config(root, protocol)
    if (cfg['schema'] != SCHEMA or cfg['conditions'] != ['P-H128-R10', 'F1-H512-R10']
            or cfg['seeds'] != [1729, 1730, 1731] or cfg['opening_count'] != 4
            or cfg['opening_plies'] != 16 or cfg['teacher_visits'] != 64
            or cfg['search'] != {'max_depth': 2, 'max_nodes': 250000, 'time_limit': 10}
            or cfg['limits'] != {'seconds': 7200, 'teacher_requests': 10000,
                               'nodes': 40000000, 'artifact_bytes': 2000000000}
            or set(cfg['players']) != {r['student'] for r in inventory(cfg)}):
        raise ValueError('frozen design or bounded resource limits differ')
    base = _path(root, cfg['output']); base.mkdir(parents=True, exist_ok=True)
    lock = base / 'RUNNING'; fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        return _run(root, protocol, cfg, base)
    finally:
        lock.unlink()


def _run(root, protocol, cfg, base):
    start = time.perf_counter()
    teacher_cfg = json.loads(_binding(root, cfg['teacher_protocol']).read_text())
    _binding(root, cfg['teacher_build'])
    identity = {'protocol_sha256': sha256_file(protocol),
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'code_sha256': {p.relative_to(root).as_posix(): sha256_file(p)
                       for p in sorted((root / 'src/jungle_nnue').rglob('*.py'))}}
    progress_path = base / 'progress.json'
    state = json.loads(progress_path.read_text()) if progress_path.exists() else {
        **identity, 'elapsed_seconds': 0., 'active': False, 'charged_nodes': 0, 'teacher_requests': 0}
    if any(state[k] != v for k, v in identity.items()):
        raise ValueError('resume code/protocol/commit changed')
    if state['active']:
        state['elapsed_seconds'] += max(0., time.time()-state['updated_wall'])
    elapsed_before = state['elapsed_seconds']; deadline = start + cfg['limits']['seconds']-elapsed_before

    def progress(active):
        state.update(active=active, elapsed_seconds=elapsed_before+time.perf_counter()-start, updated_wall=time.time())
        _write(progress_path, state)

    for folder in ('games', 'responses', 'transport'):
        (base / folder).mkdir(exist_ok=True)
    evaluators, portable = models(root, cfg)
    forbidden = set()
    data = json.loads(_binding(root, cfg['data_protocol']).read_text())
    for key in ('natural', 'r10000', 'dev'):
        with _binding(root, data['inputs'][key]).open() as stream:
            for line in stream:
                row = json.loads(line); forbidden.add(board_family(row['board'], 0, 'draw', 'none'))
    old = json.loads(_binding(root, cfg['previous_openings']).read_text())
    for item in old['games']:
        forbidden.update(_family(p) for p in Game.replay(item['log']).positions[9:])
    opening_doc = make_openings(cfg, forbidden); opening_path = base / 'openings.json'
    if opening_path.exists() and json.loads(opening_path.read_text()) != opening_doc:
        raise ValueError('saved openings changed')
    _write(opening_path, opening_doc); forward = []
    for oi, item in enumerate(opening_doc['games']):
        for p in Game.replay(item['log']).positions[-2:]:
            obs = observation(p, check_terminal=False)
            for name, model in evaluators.items():
                actual = model.predict(obs); expected = portable[name].predict(obs)
                error = max(abs(a-b) for a,b in zip(actual, expected))
                if error > 1e-10:
                    raise ValueError('frozen fast/portable evaluator mismatch')
                forward.append({'opening': oi, 'side': p.side, 'student': name, 'error': error})
    _write(base / 'forward.json', forward); del portable
    recover_responses(base); items = []; session = None; progress(False)
    with ExitStack() as stack:
        for assignment in inventory(cfg):
            opening = opening_doc['games'][assignment['opening_index']]['log']
            path = base / 'games' / (assignment['id'] + '.json')
            record = json.loads(path.read_text()) if path.exists() else {**assignment, 'schema': SCHEMA,
                'log': opening, 'turns': [], 'resignation': None, 'result': None,
                'complete': False, 'stop_reason': None, 'rejected_search': None}
            if path.exists():
                audit_game(root, record, opening, assignment, cfg, evaluators, deadline)
                if record['rejected_search']:
                    raise ValueError('inspect incomplete student search before resuming')
            game = Game.replay(record['log'])
            while not record['complete']:
                if time.perf_counter() >= deadline-60:
                    record['stop_reason'] = 'time_budget'; break
                if state['teacher_requests'] >= cfg['limits']['teacher_requests']:
                    record['stop_reason'] = 'teacher_request_budget'; break
                if state['charged_nodes'] + cfg['search']['max_nodes'] > cfg['limits']['nodes']:
                    record['stop_reason'] = 'node_budget'; break
                p = game.position; who = assignment['black'] if p.side == 1 else assignment['white']
                if who == TEACHER:
                    req = request_for(game.to_dict(), assignment['id'] + f'-ply{p.ply}', cfg['teacher_visits'])
                    answer = cached_answer(base, req)
                    answer_path = base / 'responses' / (req['id'] + '.json')
                    if answer is None:
                        if session is None:
                            folder = base / 'transport' / f'session-{time.time_ns()}'
                            session = stack.enter_context(TeacherSession(root, teacher_cfg, folder, deadline-60))
                        state['teacher_requests'] += 1; progress(True); tick = time.perf_counter()
                        try:
                            response = session.ask(req, independent=True)
                        except TimeoutError:
                            record['stop_reason'] = 'teacher_deadline'
                            record['unanswered_request'] = req['id']
                            break
                        answer = {'request': req, 'response': response, 'wall_seconds': time.perf_counter()-tick}
                        _write(answer_path, answer)
                    reference = {'path': answer_path.relative_to(root).as_posix(), 'sha256': sha256_file(answer_path)}
                    if answer['response']['action']['kind'] == 'surrender':
                        record['resignation'] = {'side': p.side, 'answer': reference}
                    else:
                        game.push(Move(*answer['response']['chosen_move']))
                        record['turns'].append({'answer': reference, 'wall_seconds': answer['wall_seconds']})
                else:
                    limits = {**cfg['search'], 'time_limit': min(cfg['search']['time_limit'], deadline-60-time.perf_counter())}
                    state['charged_nodes'] += limits['max_nodes']; progress(True)
                    s = search(p, evaluators[who], **limits)
                    state['charged_nodes'] -= limits['max_nodes']-s.nodes
                    turn = {'ply_before': p.ply, 'side': p.side, 'evaluator': who, 'tier': 'common',
                            'position_sha256': position_hash(p), 'limits': limits, 'search': s.to_dict()}
                    if not deep_accepted(s, 2):
                        record['rejected_search'] = turn; record['stop_reason'] = 'incomplete_depth'; break
                    audit_turn(p.to_dict(), turn, who, 'common', cfg['search'], evaluators[who], TerminalProof(deadline), s.move.to_list())
                    game.push(s.move); record['turns'].append(turn)
                record['log'] = game.to_dict(); record['result'] = result_for(record['log'], record['resignation'])
                record['complete'] = record['result'] is not None
                _write(path, record); progress(False)
                if len(record['turns']) % 20 == 0:
                    print('progress', assignment['id'], 'ply', game.position.ply, flush=True)
            _write(path, record); progress(False)
            checked = audit_game(root, record, opening, assignment, cfg, evaluators, deadline)
            _write(path.with_name(path.stem + '-audit.json'), {'game_sha256': sha256_file(path), 'counts': checked})
            teacher_times = [t['wall_seconds'] for t in record['turns'] if 'answer' in t]
            if record['resignation']:
                saved = json.loads(_binding(root, record['resignation']['answer']).read_text())
                teacher_times.append(saved['wall_seconds'])
            items.append({**assignment, 'path': path.relative_to(root).as_posix(), 'sha256': sha256_file(path),
                'complete': record['complete'], 'result': record['result'], 'turns': len(record['turns']), 'audit': checked,
                'student_seconds': sum(t['search']['seconds'] for t in record['turns'] if 'search' in t),
                'teacher_measured_seconds': sum(t for t in teacher_times if t is not None),
                'teacher_unknown_timing_requests': teacher_times.count(None),
                'student_nodes': sum(t['search']['nodes'] for t in record['turns'] if 'search' in t)})
            _write(base / 'partial.json', {'games': items, 'summary': summary(items)})
            print('match', assignment['id'], record['result'], 'elapsed', round(state['elapsed_seconds'], 1), flush=True)
            if sum(p.stat().st_size for p in base.rglob('*') if p.is_file()) > cfg['limits']['artifact_bytes']:
                raise ValueError('artifact budget exceeded')
            if not record['complete']:
                break
    progress(False)
    result = {**identity, 'schema': SCHEMA, 'games': items, 'summary': summary(items),
        'expected_games': len(inventory(cfg)), 'complete': len(items) == len(inventory(cfg)) and all(g['complete'] for g in items),
        'elapsed_seconds': state['elapsed_seconds'], 'charged_nodes': state['charged_nodes'],
        'teacher_requests': state['teacher_requests'], 'isolation_families': len(forbidden),
        'openings_sha256': sha256_file(opening_path), 'maximum_forward_error': max(r['error'] for r in forward),
        'training_performed': False, 'confirmation_opened': False, 'equal_compute': False}
    _write(base / 'result.json', result)
    return result
