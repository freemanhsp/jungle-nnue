"""Independent replay, exhaustive low-depth and AND/OR terminal-proof audit."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import time

from ..data.development import sha256_file
from .evaluation import FrozenEvaluator, handcrafted
from .rules import Position
from .search import MATE
from .verification import digest, exhaustive, independent_moves, independent_outcome, independent_play, replay

EPSILON = 1e-12


def flip_move(move):
    return [i // 7 * 7 + 6 - i % 7 for i in move]


def flip_state(p):
    return {**p, 'board': [v for y in range(9) for v in p['board'][y * 7:(y + 1) * 7][::-1]]}


def expected_cases(root, config):
    """Reconstruct predeclared selection and complete histories without the extractor."""
    cases, replayed = [], 0
    for item in config['source_games']:
        record = json.loads((root / item['path']).read_text())
        states = replay(record['log'])
        replayed += len(states) - 1
        turns = record['turns']
        indices = [i for i in range(len(turns)) if turns[i]['evaluator'] == 'f1-h64-soft']
        early = [i for i in indices if turns[i]['search']['completed_depth'] == 1]
        middle = sorted(indices, key=lambda i: (abs(i - (len(turns) - 1) / 2), i))[0]
        late = [i for i in indices if i <= len(turns) - 6]
        slots = defaultdict(list)
        for index, name in ((early[0] if early else indices[0], 'early'), (middle, 'middle'),
                            (late[-1] if late else indices[0], 'late')):
            slots[index].append(name)
        for index in sorted(slots):
            state_index = record['opening_plies'] + index
            p = states[state_index]
            identifier = f"{item['id']}-turn{index}"
            history = {'schema': 'jungle-game-v1', 'initial': states[0],
                       'moves': record['log']['moves'][:state_index], 'final': p,
                       'result': independent_outcome(p)}
            base = {'id': identifier, 'kind': 'loss', 'mirrored': False, 'base_id': identifier,
                    'position': p, 'position_sha256': digest(p), 'history': history,
                    'source': {**item, 'turn_index': index, 'state_index': state_index,
                               'reasons': slots[index]}, 'source_search': turns[index]['search']}
            cases.append(base)
            mp = flip_state(states[0])
            mirror_moves = []
            for row in history['moves']:
                move = flip_move(row['move'])
                mp = independent_play(mp, move)
                mirror_moves.append({'move': move, 'position_sha256': digest(mp)})
            mirror_history = {**history, 'initial': flip_state(states[0]), 'moves': mirror_moves,
                              'final': mp, 'result': independent_outcome(mp)}
            if mp != flip_state(p):
                raise ValueError('horizontal mirror is inconsistent with complete transitions')
            saved = base['source_search']
            cases.append({**base, 'id': identifier + '-mirror', 'mirrored': True,
                          'position': mp, 'position_sha256': digest(mp), 'history': mirror_history,
                          'source_search': {**saved, 'move': flip_move(saved['move']),
                                            'pv': [flip_move(m) for m in saved['pv']]}})
    for fixture in config['fixtures']:
        p = fixture['position']
        Position.from_dict(p)
        if independent_outcome(p) is not None or any(p['board'][t] for s, t in independent_moves(p)):
            raise ValueError('manual fixture is terminal or contains a root capture')
        history = {'schema': 'jungle-game-v1', 'initial': p, 'moves': [], 'final': p, 'result': None}
        base = {**fixture, 'kind': 'fixture', 'base_id': fixture['id'], 'mirrored': False,
                'position_sha256': digest(p), 'history': history}
        cases.append(base)
        mp = flip_state(p)
        cases.append({**base, 'id': fixture['id'] + '-mirror', 'mirrored': True,
                      'position': mp, 'position_sha256': digest(mp),
                      'history': {**history, 'initial': mp, 'final': mp},
                      'expected_moves': [flip_move(m) for m in fixture['expected_moves']]})
    return cases, replayed


class TerminalProof:
    """AND/OR reachability: can a specified side force its terminal win by the horizon?"""

    def __init__(self, deadline):
        self.deadline = deadline
        self.cache = {}
        self.states = 0

    def can_force(self, p, attacker, depth):
        if time.perf_counter() >= self.deadline:
            raise ValueError('independent verification time budget exceeded')
        key = (tuple(p['board']), p['side'], p['ply'], p['no_capture'],
               p['rules']['max_plies'], p['rules']['max_no_capture'], attacker, depth)
        if key in self.cache:
            return self.cache[key]
        self.states += 1
        outcome = independent_outcome(p)
        if outcome is not None:
            result = outcome['winner'] == attacker
        elif depth == 0:
            result = False
        else:
            answers = (self.can_force(independent_play(p, move), attacker, depth - 1)
                       for move in independent_moves(p))
            result = any(answers) if p['side'] == attacker else all(answers)
        self.cache[key] = result
        return result


def check_table(case, table, evaluator, deadline=math.inf):
    """Check all candidate PVs; independently solve low depths, fixtures and terminal claims."""
    if not table['complete']:
        if table['rows'] or table['chosen'] is not None or table['value'] is not None or table['best_moves']:
            raise ValueError('partial search was published as a ranking')
        return {'pv_moves': 0, 'exhaustive_moves': 0, 'oracle_moves': 0,
                'proof_states': 0, 'max_score_error': 0.}
    p, depth = case['position'], table['depth']
    legal = independent_moves(p)
    rows = table['rows']
    if (len(rows) != len(legal) or {tuple(r['move']) for r in rows} != set(legal) or
            table['finished_root_moves'] != len(legal)):
        raise ValueError('complete ranking omits or duplicates a legal root move')
    best_value = max(r['value'] for r in rows)
    best = {tuple(r['move']) for r in rows if abs(r['value'] - best_value) <= EPSILON}
    if (set(map(tuple, table['best_moves'])) != best or tuple(table['chosen']) not in best or
            abs(table['value'] - best_value) > EPSILON or table['stop_reason'] != 'full_depth'):
        raise ValueError('published ranking differs from saved candidate scores')
    audit = {'pv_moves': 0, 'exhaustive_moves': 0, 'oracle_moves': 0,
             'proof_states': 0, 'max_score_error': 0.}
    proof = TerminalProof(deadline)
    for row in rows:
        if time.perf_counter() >= deadline:
            raise ValueError('independent verification time budget exceeded')
        if not math.isfinite(row['value']) or not row['pv'] or row['pv'][0] != row['move']:
            raise ValueError('invalid candidate value or PV')
        q = p
        for move in row['pv']:
            q = independent_play(q, move)
            audit['pv_moves'] += 1
        outcome = independent_outcome(q)
        distance = len(row['pv'])
        if distance > depth or (outcome is None and distance != depth):
            raise ValueError('candidate PV stops at an incomplete depth')
        leaf = (0. if not outcome['winner'] else (MATE - distance) * outcome['winner'] * q['side']) \
            if outcome is not None else evaluator(Position.from_dict(q))
        error = abs(row['value'] - (-1) ** distance * leaf)
        if error > EPSILON:
            raise ValueError('PV terminal or leaf value differs from reported candidate score')
        audit['max_score_error'] = max(audit['max_score_error'], error)
        child = independent_play(p, row['move'])
        if depth <= 2 or case['kind'] == 'fixture':
            value = -exhaustive(child, depth - 1, evaluator, distance=1)[0]
            error = abs(value - row['value'])
            if error > EPSILON:
                raise ValueError('full-window candidate differs from independent exhaustive minimax')
            audit['max_score_error'] = max(audit['max_score_error'], error)
            audit['exhaustive_moves'] += 1
        if table['evaluator'] == 'terminal-only':
            win = proof.can_force(child, p['side'], depth - 1)
            loss = proof.can_force(child, -p['side'], depth - 1)
            expected = 1 if win else -1 if loss else 0
            actual = 1 if row['value'] > MATE / 2 else -1 if row['value'] < -MATE / 2 else 0
            if actual != expected or (win and loss):
                raise ValueError('terminal claim differs from independent AND/OR proof')
            audit['oracle_moves'] += 1
    audit['proof_states'] = proof.states
    return audit


def audit_summary(cases, tables, reported):
    """Recompute memberships, mirror scores and denominators from saved scores."""
    complete = {(t['case'], t['evaluator'], t['depth']): t for t in tables if t['complete']}
    def optimal(t):
        top = max(r['value'] for r in t['rows'])
        return {tuple(r['move']) for r in t['rows'] if abs(r['value'] - top) <= EPSILON}
    def score(t, move):
        return {tuple(r['move']): r['value'] for r in t['rows']}[tuple(move)]
    originals, fixture_rows = [], []
    differences = Counter()
    mirrors = defaultdict(lambda: {'pairs': 0, 'disjoint_best_sets': 0, 'max_score_difference': 0.})
    for c in cases:
        if c['kind'] == 'fixture':
            for key, t in complete.items():
                identifier, label, depth = key
                if identifier == c['id'] and label != 'terminal-only':
                    vals = list(r['value'] for r in t['rows'])
                    fixture_rows.append({'case': identifier, 'evaluator': label, 'depth': depth,
                        'required_depth': c['required_depth'], 'chosen': t['chosen'],
                        'chosen_matches_expected': t['chosen'] in c['expected_moves'],
                        'root_value_span': max(vals) - min(vals)})
        if c['mirrored']:
            continue
        for key, t in complete.items():
            identifier, label, depth = key
            mt = complete.get((c['id'] + '-mirror', label, depth))
            if identifier == c['id'] and mt is not None:
                row = mirrors[f'{label}/depth{depth}']
                row['pairs'] += 1
                row['disjoint_best_sets'] += not bool({tuple(flip_move(m)) for m in optimal(t)} & optimal(mt))
                row['max_score_difference'] = max(row['max_score_difference'],
                    max(abs(r['value'] - score(mt, flip_move(r['move']))) for r in t['rows']))
        if c['kind'] != 'loss':
            continue
        saved = c['source_search']
        ranks = {}
        for depth in (1, 2, 3, 4):
            soft = complete.get((c['id'], 'f1-h64-soft', depth))
            hand = complete.get((c['id'], 'handcrafted', depth))
            if soft:
                ranks[str(depth)] = {'chosen': soft['chosen'],
                    'saved_move_is_best': tuple(saved['move']) in optimal(soft),
                    'saved_move_value': score(soft, saved['move']), 'best_value': soft['value']}
            if soft and hand:
                differences[f'depth{depth}_compared'] += 1
                differences[f'depth{depth}_disjoint'] += not bool(optimal(soft) & optimal(hand))
        old = complete.get((c['id'], 'f1-h64-soft', saved['completed_depth']))
        row = {'case': c['id'], 'source': c['source'], 'ply': c['position']['ply'],
               'original_move': saved['move'], 'original_completed_depth': saved['completed_depth'],
               'original_score_error': abs(score(old, saved['move']) - saved['value']) if old else None,
               'same_depth_move_is_best': tuple(saved['move']) in optimal(old) if old else None,
               'soft_rankings': ranks}
        oracle = complete.get((c['id'], 'terminal-only', 4))
        if oracle:
            value = score(oracle, saved['move'])
            row.update({'saved_move_four_ply_result': 'win' if value > MATE / 2 else
                        'loss' if value < -MATE / 2 else 'unresolved_or_draw',
                        'all_moves_four_ply_loss': max(r['value'] for r in oracle['rows']) < -MATE / 2,
                        'avoidable_four_ply_loss': value < -MATE / 2 and
                            max(r['value'] for r in oracle['rows']) >= -MATE / 2,
                        'four_ply_reference_best_moves': oracle['best_moves']})
        originals.append(row)
    counts = {'original_states': len(originals), 'original_games': len({r['source']['id'] for r in originals}),
              'saved_depth_counts': dict(Counter(str(r['original_completed_depth']) for r in originals)),
              'same_depth_reproduced': sum(r['same_depth_move_is_best'] is True for r in originals),
              'max_saved_score_error': max((r['original_score_error'] for r in originals
                                           if r['original_score_error'] is not None), default=0.),
              'depth_one_changed_when_two_completed': sum(r['original_completed_depth'] == 1 and
                   '2' in r['soft_rankings'] and not r['soft_rankings']['2']['saved_move_is_best'] for r in originals),
              'avoidable_four_ply_losses': sum(r.get('avoidable_four_ply_loss', False) for r in originals),
              'already_four_ply_forced_losses': sum(r.get('all_moves_four_ply_loss', False) for r in originals)}
    for depth in (2, 3, 4):
        counts[f'saved_move_not_best_at_depth{depth}'] = sum(str(depth) in r['soft_rankings'] and
              not r['soft_rankings'][str(depth)]['saved_move_is_best'] for r in originals)
    expected = {'counts': counts, 'same_depth_disagreement': dict(differences),
                'mirror_checks': dict(mirrors), 'original_states': originals, 'fixtures': fixture_rows}
    if reported != expected:
        raise ValueError('saved diagnostic summary differs from independent aggregation')
    if counts['max_saved_score_error'] > EPSILON or any(r['same_depth_move_is_best'] is False for r in originals):
        raise ValueError('original budget search does not reproduce at the completed depth')


def verify(root: Path, run_path: Path, output: Path):
    if output.exists():
        raise ValueError('preserve existing decision verification')
    start = time.perf_counter()
    report = json.loads((run_path / 'result.json').read_text())
    config = report['protocol']
    deadline = start + config['verification_limit_seconds']
    for path, expected in report['code_sha256'].items():
        if sha256_file(root / path) != expected:
            raise ValueError('run implementation changed: ' + path)
    for item in (config['source_result'], config['exports'], *config['source_games'],
                 {'path': report['protocol_path'], 'sha256': report['protocol_sha256']},
                 {'path': report['cases_path'], 'sha256': report['cases_sha256']},
                 {'path': report['tables_path'], 'sha256': report['tables_sha256']}):
        if sha256_file(root / item['path']) != item['sha256']:
            raise ValueError('diagnostic input/evidence changed: ' + item['path'])
    if json.loads((root / report['protocol_path']).read_text()) != config:
        raise ValueError('embedded protocol differs from committed input')
    cases = json.loads((root / report['cases_path']).read_text())['cases']
    expected, source_moves = expected_cases(root, config)
    if cases != expected:
        raise ValueError('extracted states, histories, mirror or source turns differ')
    models = {'handcrafted': handcrafted, 'terminal-only': lambda p: 0.}
    for item in json.loads((root / config['exports']['path']).read_text())['models']:
        models[item['condition']] = FrozenEvaluator.load(root / item['path'], item['sha256'])
    tables = [json.loads(line) for line in (root / report['tables_path']).read_text().splitlines()]
    by_id = {c['id']: c for c in cases}
    expected_keys = set()
    for c in cases:
        expected_keys.update((c['id'], label, depth) for label in config['evaluators'] for depth in config['depths'])
        expected_keys.add((c['id'], 'terminal-only', config['terminal_reference_depth']))
        if c['kind'] == 'fixture':
            expected_keys.update((c['id'], config['fixture_evaluator'], depth) for depth in config['depths'])
    actual_keys = [(t['case'], t['evaluator'], t['depth']) for t in tables]
    if len(set(actual_keys)) != len(actual_keys) or not set(actual_keys) <= expected_keys:
        raise ValueError('duplicate or undeclared ranking table')
    complete = len(tables) == len(expected_keys) and all(t['complete'] for t in tables)
    if (report['complete'] != complete or report['tables'] != len(tables) or
            report['complete_tables'] != sum(t['complete'] for t in tables) or
            report['expected_tables'] != len(expected_keys) or report['cases'] != len(cases) or
            report['nodes'] != sum(t['nodes'] for t in tables) or report['nodes'] > config['max_total_nodes'] or
            report['seconds'] > config['runtime_limit_seconds'] + 1. or
            report['artifact_bytes'] > config['max_artifact_bytes'] or
            report['artifact_bytes'] != sum((root / path).stat().st_size for path in
                (report['cases_path'], report['tables_path'], str((run_path / 'result.json').relative_to(root))))):
        raise ValueError('run inventory, completion status or total budget differs')
    totals = Counter()
    max_error = 0.
    for t in tables:
        if not 0 <= t['evaluations'] <= t['nodes'] <= config['max_nodes_per_table']:
            raise ValueError('table budget/statistics inconsistent')
        audit = check_table(by_id[t['case']], t, models[t['evaluator']], deadline)
        max_error = max(max_error, audit.pop('max_score_error'))
        totals.update(audit)
    for c in cases:
        if c['kind'] == 'fixture':
            _, best = exhaustive(c['position'], c['required_depth'], lambda p: 0.)
            if best != set(map(tuple, c['expected_moves'])):
                raise ValueError('manual noncapture answers differ from exhaustive terminal search')
    audit_summary(cases, tables, report['summary'])
    if time.perf_counter() > deadline:
        raise ValueError('independent verification time budget exceeded')
    result = {'schema': 'jungle-decision-independent-verification-v1',
              'result_sha256': sha256_file(run_path / 'result.json'), 'complete': complete,
              'cases_checked': len(cases), 'tables_checked': len(tables),
              'source_game_moves_replayed': source_moves, **dict(totals),
              'max_score_error': max_error, 'seconds': time.perf_counter() - start,
              'new_training': False, 'new_games': False, 'old_d_e_opened': False,
              'scope': 'independent extraction/replay; all candidate PVs; exhaustive low depths/fixtures; AND/OR all terminal-reference claims; independent summary'}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return result
