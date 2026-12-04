"""Independently audit saved Dandelion games; never search or call native code."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

_root_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_root_parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
_root_args, _ = _root_parser.parse_known_args()
PROJECT_ROOT = _root_args.root.expanduser().resolve()
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
from jungle_nnue.capacity_restart_matches import WideF1Evaluator
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.katago_v201 import board_family
from jungle_nnue.data.standard_teacher import assets
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.decision_verification import TerminalProof
from jungle_nnue.engine.depth_match_verification import audit_turn
from jungle_nnue.engine.rules import Position, initial_position
from jungle_nnue.engine.search import MATE
from jungle_nnue.engine.teacher import checked_sources
from jungle_nnue.engine.teacher_v2 import audit as audit_teacher
from jungle_nnue.engine.verification import (independent_moves, independent_outcome,
    independent_play, replay)
from jungle_nnue.inference import CPUModel
from jungle_nnue.leaf_transfer_matches import FastEvaluator
from jungle_nnue.pikafish_transfer.inference import TransferCPU


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def project_path(root, value):
    path = Path(value)
    require(not path.is_absolute() and '..' not in path.parts, 'expected relative project path')
    return root / path


def bound(root, item):
    path = project_path(root, item['path'])
    require(sha256_file(path) == item['sha256'], 'bound file changed: ' + item['path'])
    return path


def load(path):
    return json.loads(path.read_text())


def expected_inventory():
    rows = []
    for opening in range(4):
        for seed in (1729, 1730, 1731):
            for condition in ('P-H128-R10', 'F1-H512-R10'):
                student = f'{condition}-seed{seed}'
                for swap in (0, 1):
                    rows.append({'id': f'{student}-opening{opening}-swap{swap}',
                        'student': student, 'condition': condition, 'seed': seed,
                        'opening_index': opening, 'swap': swap,
                        'black': student if swap == 0 else 'Dandelion',
                        'white': 'Dandelion' if swap == 0 else student})
    return rows


def wdl(rows):
    rows = [r for r in rows if r['student_result'] != 'unfinished']
    counts = Counter(r['student_result'] for r in rows)
    return {'games': len(rows), 'wins': counts['win'], 'draws': counts['draw'],
        'losses': counts['loss'],
        'score_fraction': (counts['win'] + counts['draw'] / 2) / len(rows) if rows else None,
        'terminal_reasons': dict(Counter(r['result']['reason'] for r in rows))}


def distribution(values):
    return {'count': len(values), 'sum': sum(values), 'mean': statistics.mean(values),
            'median': statistics.median(values), 'min': min(values), 'max': max(values)} if values else {'count': 0}


def verify_transport(base, deadline):
    """Stream large native responses; retain only hashes and request identities."""
    successful = {}; request_hashes = {}; sessions = []; total_requests = 0
    for folder in sorted((base / 'transport').glob('session-*')):
        requests = []; responses = []; tails = []
        hashes = {}
        for name, target in (('requests.jsonl', requests), ('responses.jsonl', responses)):
            path = folder / name; hashes[name] = sha256_file(path)
            with path.open() as stream:
                for line in stream:
                    require(time.perf_counter() < deadline, 'verification time budget exceeded')
                    if not line.endswith('\n'):
                        require(not stream.read(), 'torn transport line is not final')
                        tails.append(name); break
                    row = json.loads(line)
                    if name == 'requests.jsonl':
                        fingerprint = canonical(row); identifier = row['id']
                        require(identifier not in request_hashes or request_hashes[identifier] == fingerprint,
                                'native retry changed request history')
                        request_hashes[identifier] = fingerprint
                        target.append((identifier, fingerprint))
                    else:
                        target.append((row['id'], row.get('status'), canonical(row)))
        require(len(requests) == len({r[0] for r in requests}), 'duplicate request inside native session')
        require(len(responses) <= len(requests), 'extra native responses')
        statuses = Counter()
        for (identifier, request_hash), (response_id, status, response_hash) in zip(requests, responses):
            require(identifier == response_id, 'native response ordering differs')
            statuses[status] += 1
            if status == 'ok':
                pair = (request_hash, response_hash)
                require(identifier not in successful or successful[identifier] == pair,
                        'different native successes for the same request')
                successful[identifier] = pair
        error_path = folder / 'stderr.log'; hashes['stderr.log'] = sha256_file(error_path)
        total_requests += len(requests)
        sessions.append({'session': folder.name, 'requests': len(requests), 'responses': len(responses),
            'unanswered': len(requests) - len(responses), 'statuses': dict(statuses),
            'torn_final_lines': tails, 'sha256': hashes})
    return successful, request_hashes, total_requests, sessions


def result_scope(report, inventory, allow_budget_stop):
    require(report['expected_games'] == len(inventory) == 48, 'expected schedule differs')
    games = report['games']
    require(0 < len(games) <= len(inventory) and
            [r['id'] for r in games] == [r['id'] for r in inventory[:len(games)]],
            'saved games must be an ordered schedule prefix')
    complete = len(games) == len(inventory) and all(r['complete'] for r in games)
    require(report['complete'] is complete, 'reported batch completeness differs')
    if not complete:
        require(allow_budget_stop, 'verification requires all 48 games or explicit --allow-budget-stop')
        require(all(r['complete'] for r in games[:-1]) and not games[-1]['complete']
                and games[-1]['result'] is None, 'only the last budget-stopped game may be unfinished')
    return inventory[:len(games)]


def unanswered_budget_request(record, assignment, native_success, native_requests):
    if record['stop_reason'] == 'time_budget':
        require(record.get('unanswered_request') is None, 'time-budget stop unexpectedly contains pending request')
        return None
    require(record['stop_reason'] == 'teacher_deadline', 'unsupported unfinished stop reason')
    log = record['log']; p = log['final']
    who = assignment['black'] if p['side'] == 1 else assignment['white']
    identifier = assignment['id'] + f"-ply{p['ply']}"
    request = {'id': identifier, 'initial': log['initial'],
               'moves': [r['move'] for r in log['moves']], 'mode': 'recommend', 'visits': 64}
    require(who == 'Dandelion' and record.get('unanswered_request') == identifier
            and identifier not in native_success and native_requests.get(identifier) == canonical(request),
            'unanswered teacher request does not match partial final history/side')
    return request


def verify(root, protocol, output, seconds, allow_budget_stop=False):
    started = time.perf_counter(); deadline = started + seconds
    cfg = load(protocol); base = project_path(root, cfg['output'])
    require(not output.exists(), 'preserve previous verification output')
    require(not (base / 'RUNNING').exists(), 'match process is still running or lock requires inspection')
    result_path = base / 'result.json'; report = load(result_path)
    assignments = result_scope(report, expected_inventory(), allow_budget_stop)
    if not report['complete']:
        require(cfg['limits']['seconds'] - 60 <= report['elapsed_seconds'] <= cfg['limits']['seconds'],
                'incomplete batch did not reach its frozen time budget')
    require(cfg['schema'] == report['schema'] == 'jungle-dandelion-matches-v1', 'schema differs')
    require(cfg['conditions'] == ['P-H128-R10', 'F1-H512-R10'] and cfg['seeds'] == [1729, 1730, 1731]
            and cfg['opening_count'] == 4 and cfg['opening_plies'] == 16 and cfg['teacher_visits'] == 64
            and cfg['search'] == {'max_depth': 2, 'max_nodes': 250000, 'time_limit': 10}, 'design differs')
    require(not report['training_performed'] and not report['confirmation_opened']
            and not report['equal_compute'], 'scope claims differ')
    require(sha256_file(protocol) == report['protocol_sha256'], 'protocol hash differs')
    committed = subprocess.check_output(['git', 'show', report['git_head'] + ':' +
        protocol.relative_to(root).as_posix()], cwd=root)
    require(committed == protocol.read_bytes(), 'protocol was not frozen in reported commit')
    sources = {p.relative_to(root).as_posix(): sha256_file(p)
               for p in (root / 'src/jungle_nnue').rglob('*.py')}
    require(sources == report['code_sha256'], 'frozen source inventory or hashes differ')
    teacher_cfg = load(bound(root, cfg['teacher_protocol'])); built = load(bound(root, cfg['teacher_build']))
    require(built['protocol_sha256'] == cfg['teacher_protocol']['sha256'], 'teacher build protocol differs')
    for name, expected in built['code_sha256'].items():
        require(sha256_file(project_path(root, name)) == expected, 'teacher source changed: ' + name)
    require(sha256_file(project_path(root, built['binary'])) == built['binary_sha256'], 'native binary changed')
    checked_sources(root, teacher_cfg); asset_manifest, _ = assets(root, teacher_cfg)
    require(asset_manifest == built['model_assets'], 'teacher build assets differ')
    training = load(bound(root, cfg['training_result'])); models = {}; portable = {}
    for name, player in cfg['players'].items():
        binding = player['binding']; trial = [r for r in training['trials']
            if r['condition'] == binding['condition'] and r['seed'] == binding['seed']]
        require(len(trial) == 1 and all(trial[0][k] == player[k] for k in ('path', 'sha256', 'spec', 'binding'))
                and trial[0]['selected_step'] == binding['step']
                and name == f"{binding['condition']}-seed{binding['seed']}", 'frozen model selection differs')
        document = load(bound(root, player)); f1 = player['spec']['kind'] == 'f1'
        models[name] = (WideF1Evaluator if f1 else FastEvaluator)(document, player['spec'], binding)
        portable[name] = (CPUModel if f1 else TransferCPU)(document)
    inventory = expected_inventory()
    require(set(models) == {r['student'] for r in inventory}, 'six frozen players required')
    data_cfg = load(bound(root, cfg['data_protocol'])); forbidden = set()
    for key in ('natural', 'r10000', 'dev'):
        with bound(root, data_cfg['inputs'][key]).open() as stream:
            for line in stream:
                forbidden.add(board_family(json.loads(line)['board'], 0, 'draw', 'none'))
    def family(state):
        return board_family(observation(Position.from_dict(state), check_terminal=False)['board'], 0, 'draw', 'none')
    old = load(bound(root, cfg['previous_openings']))
    for item in old['games']:
        forbidden.update(family(p) for p in replay(item['log'])[9:])
    require(len(forbidden) == report['isolation_families'], 'isolation-family count differs')
    openings_path = base / 'openings.json'; opening_doc = load(openings_path)
    require(sha256_file(openings_path) == report['openings_sha256'] and len(opening_doc['games']) == 4
            and opening_doc['public_prefix_plies'] == 8, 'opening binding differs')
    selected = []; rejected = []; seen = set(); forward = []
    for seed in range(cfg['opening_seed'], cfg['opening_seed'] + 10000):
        rng = random.Random(seed); states = [initial_position().to_dict()]; moves = []
        for _ in range(16):
            if independent_outcome(states[-1]) is not None:
                break
            move = list(rng.choice(sorted(independent_moves(states[-1]))))
            moves.append(move); states.append(independent_play(states[-1], move))
        families = {family(p) for p in states[9:]}
        if len(moves) != 16 or independent_outcome(states[-1]) is not None or families & (forbidden | seen):
            rejected.append(seed); continue
        item = opening_doc['games'][len(selected)]
        require(item['seed'] == seed and replay(item['log']) == states
                and [r['move'] for r in item['log']['moves']] == moves, 'opening generation differs')
        for state in states[-2:]:
            obs = observation(Position.from_dict(state), check_terminal=False)
            for name in cfg['players']:
                error = max(abs(a-b) for a, b in zip(models[name].predict(obs), portable[name].predict(obs)))
                require(error <= 1e-10, 'fast/portable model evaluation differs')
                forward.append({'opening': len(selected), 'side': state['side'], 'student': name, 'error': error})
        selected.append(seed); seen.update(families)
        if len(selected) == 4:
            break
    require(len(selected) == 4 and rejected == opening_doc['rejected_seeds'], 'opening rejection recipe differs')
    require(forward == load(base / 'forward.json') and max(r['error'] for r in forward) == report['maximum_forward_error'],
            'saved forward audit differs')
    del portable
    native_success, native_requests, physical_requests, sessions = verify_transport(base, deadline)
    used_answers = set(); unanswered_requests = {}; rows = []; totals = Counter(); stage_visits = Counter(); stage_seconds = []
    teacher_times = []; student_times = []; teacher_nn_rows = 0; max_leaf_error = 0.
    for assignment, item in zip(assignments, report['games']):
        require(time.perf_counter() < deadline, 'verification time budget exceeded')
        require(all(item[k] == v for k, v in assignment.items()), 'summary assignment differs')
        path = bound(root, item); record = load(path); states = replay(record['log']); log = record['log']
        require(path == base / 'games' / (assignment['id'] + '.json'), 'game saved outside expected path')
        require(all(record[k] == v for k, v in assignment.items()), 'game assignment differs')
        opening = opening_doc['games'][assignment['opening_index']]['log']
        require(log['initial'] == opening['initial'] and log['moves'][:16] == opening['moves']
                and states[16] == opening['final'] and len(record['turns']) == len(states) - 17, 'game opening/turn boundaries differ')
        require(record['schema'] == cfg['schema'] and record['rejected_search'] is None
                and record['complete'] == item['complete']
                and (record['stop_reason'] is None if item['complete']
                     else record['stop_reason'] in ('time_budget', 'teacher_deadline')),
                'game completeness/stop reason or rejected search differs')
        counts = Counter(); proof = TerminalProof(deadline); local_teacher_times = []; local_student_times = []; nodes = 0
        student_diagnostics = []
        def check_answer(reference, state_index, move, surrender=False):
            nonlocal teacher_nn_rows
            answer_path = bound(root, reference); saved = load(answer_path); p = states[state_index]
            identifier = assignment['id'] + f"-ply{p['ply']}"
            require(answer_path == base / 'responses' / (identifier + '.json') and identifier not in used_answers,
                    'answer path reused or differs')
            request = {'id': identifier, 'initial': log['initial'],
                'moves': [r['move'] for r in log['moves'][:state_index]], 'mode': 'recommend', 'visits': 64}
            require(saved['request'] == request and identifier in native_success
                    and native_success[identifier] == (canonical(request), canonical(saved['response'])),
                    'saved teacher history/response differs from physical native transport')
            response = saved['response']; verified = audit_teacher(request, response, independent=True)
            require(response['chosen_move'] == move and response['action']['kind'] == ('surrender' if surrender else 'move'),
                    'teacher move or surrender differs')
            elapsed = saved['wall_seconds']
            require(elapsed is None or math.isfinite(elapsed) and elapsed >= 0, 'invalid teacher duration')
            local_teacher_times.append(elapsed); used_answers.add(identifier)
            teacher_nn_rows += response['nn_rows']
            for stage in response['search_stages']:
                require(math.isfinite(stage['seconds']) and stage['seconds'] >= 0, 'invalid native stage time')
                stage_visits[f"stage{stage['stage']}:visits{stage['values']['visits']}"] += 1
                stage_seconds.append(stage['seconds'])
            if surrender:
                counts['resignations'] += 1
            else:
                counts['teacher_turns'] += 1
                counts['teacher_pv_halfmoves'] += verified['pv_halfmoves_audited']
            return elapsed
        for i, turn in enumerate(record['turns'], 16):
            require(time.perf_counter() < deadline, 'verification time budget exceeded')
            p = states[i]; actual_move = log['moves'][i]['move']
            who = assignment['black'] if p['side'] == 1 else assignment['white']
            if who == 'Dandelion':
                require(turn['wall_seconds'] == check_answer(turn['answer'], i, actual_move), 'teacher move timing differs')
            else:
                search = turn['search']; depth = search['completed_depth']; value = search['value']
                require(depth == 2 or depth == 1 and search['stop_reason'] == 'proven_win' and value == MATE - 1,
                        'student played an incomplete search')
                checked = audit_turn(p, turn, who, 'common', cfg['search'], models[who], proof, actual_move)
                counts['student_turns'] += 1; counts['student_pv_moves'] += checked['pv_moves']
                counts['terminal_proofs'] += checked['terminal_proofs']
                max_leaf_error = max(max_leaf_error, checked['score_error'])
                local_student_times.append(search['seconds']); nodes += search['nodes']
                student_diagnostics.append({'ply_before': p['ply'], 'value': value, 'pv': search['pv'],
                    'completed_depth': depth, 'move': search['move'],
                    'score_kind': 'forced_terminal_score' if abs(value) > MATE / 2 else 'searched_win_minus_loss'})
        outcome = independent_outcome(states[-1]); resignation = record['resignation']
        if resignation is not None:
            p = states[-1]; who = assignment['black'] if p['side'] == 1 else assignment['white']
            require(outcome is None and who == 'Dandelion' and resignation['side'] == p['side'], 'invalid resignation side/state')
            check_answer(resignation['answer'], len(states)-1, None, True)
            outcome = {'winner': -p['side'], 'reason': 'teacher_resignation'}
        require((outcome is not None) == item['complete'] and item['result'] == record['result'] == outcome,
                'independent outcome/completeness differs')
        if not item['complete']:
            pending = unanswered_budget_request(record, assignment, native_success, native_requests)
            if pending:
                require(not (base / 'responses' / (pending['id'] + '.json')).exists(),
                        'unanswered request has a cached successful response')
                unanswered_requests[pending['id']] = pending
        require(item['turns'] == len(record['turns']) and item['audit'] == dict(counts), 'saved game counts differ')
        receipt = load(path.with_name(path.stem + '-audit.json'))
        require(receipt == {'game_sha256': item['sha256'], 'counts': dict(counts)}, 'game audit receipt differs')
        require(item['student_nodes'] == nodes and item['student_seconds'] == sum(local_student_times)
                and item['teacher_measured_seconds'] == sum(t for t in local_teacher_times if t is not None)
                and item['teacher_unknown_timing_requests'] == local_teacher_times.count(None), 'saved resources differ')
        winner = outcome['winner'] if outcome else None
        student_side = 1 if assignment['black'] == assignment['student'] else -1
        repeats = Counter((tuple(p['board']), p['side']) for p in states[16:])
        rows.append({**assignment, 'result': outcome,
            'complete': item['complete'], 'stop_reason': record['stop_reason'],
            'student_result': 'unfinished' if outcome is None else 'draw' if winner == 0 else 'win' if winner == student_side else 'loss',
            'student_color': 'black' if student_side == 1 else 'white',
            'final_ply': states[-1]['ply'], 'played_plies': len(record['turns']),
            'final_no_capture': states[-1]['no_capture'],
            'captures_after_opening': sum(bool(x) for x in states[16]['board']) - sum(bool(x) for x in states[-1]['board']),
            'board_side_repeat_occurrences': sum(n-1 for n in repeats.values()),
            'max_board_side_occurrences': max(repeats.values()),
            'student_turns': len(local_student_times), 'teacher_decisions': len(local_teacher_times),
            'student_nodes': nodes, 'student_seconds': sum(local_student_times),
            'teacher_measured_seconds': item['teacher_measured_seconds'],
            'teacher_unknown_timing_requests': local_teacher_times.count(None),
            'last_three_student_decisions': student_diagnostics[-3:]})
        totals.update(counts); totals['student_nodes'] += nodes
        teacher_times.extend(local_teacher_times); student_times.extend(local_student_times)
        print('verified', assignment['id'], outcome, flush=True)
    require(set(native_success) == used_answers == {p.stem for p in (base / 'responses').glob('*.json')},
            'extra/missing native successes or cached answers')
    require(set(native_requests) == used_answers | set(unanswered_requests),
            'native request has neither a verified game decision nor a verified budget-stopped request')
    grouped = {}
    for field in ('condition', 'student'):
        for name in sorted({r[field] for r in rows}):
            grouped[name] = wdl([r for r in rows if r[field] == name])
    require(grouped == report['summary'], 'saved WDL summary differs')
    progress = load(base / 'progress.json')
    for key in ('protocol_sha256', 'git_head', 'code_sha256', 'elapsed_seconds', 'charged_nodes', 'teacher_requests'):
        require(progress[key] == report[key], 'final progress/result differs: ' + key)
    require(not progress['active'] and physical_requests == report['teacher_requests']
            and totals['student_nodes'] <= report['charged_nodes'] <= cfg['limits']['nodes']
            and 0 <= report['elapsed_seconds'] <= cfg['limits']['seconds']
            and physical_requests <= cfg['limits']['teacher_requests'], 'cumulative resource accounting differs')
    artifact_bytes = sum(p.stat().st_size for p in base.rglob('*') if p.is_file())
    require(artifact_bytes <= cfg['limits']['artifact_bytes'], 'artifact budget exceeded')
    breakdown = {}
    for field in ('student_color', 'opening_index'):
        breakdown[field] = {condition: {str(value): wdl([r for r in rows if r['condition'] == condition and r[field] == value])
            for value in sorted({r[field] for r in rows})} for condition in cfg['conditions']}
    result = {'schema': 'jungle-dandelion-matches-verification-v1', 'verified_utc': datetime.now(timezone.utc).isoformat(),
        'result_sha256': sha256_file(result_path), 'protocol_sha256': report['protocol_sha256'],
        'run_git_head': report['git_head'], 'verifier_sha256': sha256_file(Path(__file__)),
        'verified_saved_records': True, 'complete': report['complete'],
        'expected_games': 48, 'games': sum(r['complete'] for r in rows),
        'saved_records': len(rows), 'unfinished_games': sum(not r['complete'] for r in rows),
        'unstarted_games': 48 - len(rows),
        'opening_clusters': len({r['opening_index'] for r in rows if r['complete']}),
        'generated_opening_clusters': 4, 'allow_budget_stop': allow_budget_stop, 'equal_compute': False,
        'summary': grouped, 'breakdown': breakdown, 'game_metrics': rows, 'audit_totals': dict(totals),
        'maximum_student_pv_score_error': max_leaf_error, 'maximum_forward_error': report['maximum_forward_error'],
        'final_plies': distribution([r['final_ply'] for r in rows if r['complete']]),
        'unanswered_teacher_requests': [{'id': identifier, 'request_sha256': canonical(request),
                                        'history_plies': len(request['moves']), 'status': 'unanswered_at_budget_stop'}
                                       for identifier, request in unanswered_requests.items()],
        'teacher_measured_seconds_per_request': distribution([t for t in teacher_times if t is not None]),
        'teacher_unknown_timing_requests': teacher_times.count(None),
        'student_search_seconds_per_turn': distribution(student_times),
        'native_stage_seconds': distribution(stage_seconds), 'native_stage_visit_counts': dict(stage_visits),
        'native_nn_rows': teacher_nn_rows, 'native_physical_requests': physical_requests, 'native_sessions': sessions,
        'charged_student_nodes': report['charged_nodes'],
        'conservative_unattributed_node_reserve': report['charged_nodes'] - totals['student_nodes'],
        'run_elapsed_seconds': report['elapsed_seconds'], 'artifacts_bytes_before_verification': artifact_bytes,
        'verification_seconds': time.perf_counter()-started, 'native_calls_performed': 0,
        'new_searches_performed': 0, 'training_performed': False, 'confirmation_opened': False}
    require(time.perf_counter() < deadline, 'verification time budget exceeded')
    with output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT, help='project checkout whose frozen code and artifacts are audited')
    parser.add_argument('--protocol', default='configs/experiments/dandelion-matches-v1.json')
    parser.add_argument('--output', default='artifacts/runs/dandelion-matches/v1/verification.json')
    parser.add_argument('--seconds', type=float, default=600)
    parser.add_argument('--allow-budget-stop', action='store_true',
                        help='audit a frozen time-budget stop without counting the unfinished game as a result')
    args = parser.parse_args(); root = args.root.expanduser().resolve()
    require(math.isfinite(args.seconds) and 0 < args.seconds <= 1800, 'verification budget must be within 1800 seconds')
    verified = verify(root, project_path(root, args.protocol), project_path(root, args.output), args.seconds, args.allow_budget_stop)
    print(json.dumps({'games': verified['games'], 'summary': verified['summary'],
                      'seconds': verified['verification_seconds']}, ensure_ascii=False, indent=2))
