"""Bounded, exact-at-depth root rankings from already observed losing games."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess
import time

from ..data.development import sha256_file
from ..data.supervision_study import committed_config
from .diagnostic import load_evaluators
from .game import Game, position_hash
from .rules import Move, Position, adjudicate, legal_moves, _play_legal
from .search import MATE, ordered_moves

TOLERANCE = 1e-12


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def mirror_square(square):
    return square // 7 * 7 + 6 - square % 7


def mirror_position(position):
    board = [0] * 63
    for square, piece in enumerate(position.board):
        board[mirror_square(square)] = piece
    return Position(tuple(board), position.side, position.ply, position.no_capture, position.rules)


def mirror_move(move):
    return [mirror_square(move[0]), mirror_square(move[1])]


def mirror_history(history):
    game = Game(mirror_position(Position.from_dict(history['initial'])))
    for row in history['moves']:
        game.push(Move(*mirror_move(row['move'])))
    return game.to_dict()


def selected_turns(turns):
    """Selection depends on saved turn metadata, never on new evaluator scores."""
    soft = [i for i, turn in enumerate(turns) if turn['evaluator'] == 'f1-h64-soft']
    if not soft:
        raise ValueError('loss game contains no soft F1 turns')
    early = next((i for i in soft if turns[i]['search']['completed_depth'] == 1), soft[0])
    middle = min(soft, key=lambda i: (abs(2 * i - (len(turns) - 1)), i))
    late = max((i for i in soft if len(turns) - i >= 6), default=soft[0])
    reasons = defaultdict(list)
    for index, reason in ((early, 'early'), (middle, 'middle'), (late, 'late')):
        reasons[index].append(reason)
    return sorted(reasons.items())


def checked_inputs(root, config):
    if config['schema'] != 'jungle-fixed-depth-decision-protocol-v1':
        raise ValueError('unknown decision protocol')
    if (config['selection'] != ['first_depth_one_or_first', 'closest_to_turn_midpoint',
                                'last_with_six_plies_remaining'] or config['mirror'] != 'horizontal'):
        raise ValueError('unsupported selection recipe')
    for item in (config['source_result'], config['exports'], *config['source_games']):
        if sha256_file(root / item['path']) != item['sha256']:
            raise ValueError('frozen input changed: ' + item['path'])
    source = json.loads((root / config['source_result']['path']).read_text())
    for path, expected in source['code_sha256'].items():
        if sha256_file(root / path) != expected:
            raise ValueError('preserve the frozen 0015 implementation: ' + path)
    expected_games = []
    for item in source['games']:
        side = 1 if item['black'] == 'f1-h64-soft' else -1
        if item['pair'] == ['handcrafted', 'f1-h64-soft'] and item['result']['winner'] == -side:
            expected_games.append({key: item[key] for key in ('id', 'path', 'sha256')})
    if expected_games != config['source_games']:
        raise ValueError('source games differ from the six observed soft F1 losses')
    exports = json.loads((root / config['exports']['path']).read_text())
    if exports != json.loads((root / 'docs/experiments/rules-search-baseline/exports.json').read_text()):
        raise ValueError('exports differ from checked frozen evidence')
    return source, exports


def prepare_cases(root, config):
    checked_inputs(root, config)
    cases = []
    for item in config['source_games']:
        record = json.loads((root / item['path']).read_text())
        game = Game.replay(record['log'])
        offset = record['opening_plies']
        if len(game.moves) - offset != len(record['turns']):
            raise ValueError('saved turn/log lengths differ')
        for turn_index, reasons in selected_turns(record['turns']):
            index = offset + turn_index
            history = Game(game.positions[0])
            for move in game.moves[:index]:
                history.push(move)
            turn = record['turns'][turn_index]
            if history.position.ply != turn['ply_before'] or history.position.side != turn['side']:
                raise ValueError('source turn is attached to the wrong state')
            identifier = f"{item['id']}-turn{turn_index}"
            base = {'id': identifier, 'kind': 'loss', 'mirrored': False, 'base_id': identifier,
                    'position': history.position.to_dict(), 'position_sha256': position_hash(history.position),
                    'history': history.to_dict(), 'source': {**item, 'turn_index': turn_index,
                                                           'state_index': index, 'reasons': reasons},
                    'source_search': turn['search']}
            cases.append(base)
            mirrored = mirror_history(base['history'])
            transformed_search = {**turn['search'], 'move': mirror_move(turn['search']['move']),
                                  'pv': [mirror_move(m) for m in turn['search']['pv']]}
            cases.append({**base, 'id': identifier + '-mirror', 'mirrored': True,
                          'position': mirrored['final'], 'history': mirrored,
                          'position_sha256': position_hash(Position.from_dict(mirrored['final'])),
                          'source_search': transformed_search})
    for fixture in config['fixtures']:
        p = Position.from_dict(fixture['position'])
        if adjudicate(p) is not None or any(p.board[m.target] for m in legal_moves(p)):
            raise ValueError('fixture must be nonterminal with exclusively noncapture root moves')
        base = {**fixture, 'kind': 'fixture', 'base_id': fixture['id'], 'mirrored': False,
                'position_sha256': position_hash(p), 'history': Game(p).to_dict()}
        cases.append(base)
        mirror = mirror_position(p)
        cases.append({**base, 'id': fixture['id'] + '-mirror', 'mirrored': True,
                      'position': mirror.to_dict(), 'position_sha256': position_hash(mirror),
                      'history': Game(mirror).to_dict(),
                      'expected_moves': [mirror_move(m) for m in fixture['expected_moves']]})
    if len(cases) > config['max_cases']:
        raise ValueError('case budget exceeded')
    return cases


class SearchInterrupted(Exception):
    pass


@dataclass
class NodeBudget:
    limit: int
    deadline: float
    used: int = 0

    def consume(self):
        if time.perf_counter() >= self.deadline:
            raise SearchInterrupted('time_budget')
        if self.used >= self.limit:
            raise SearchInterrupted('total_node_budget')
        self.used += 1


def rank_moves(position, evaluator, depth, *, max_nodes=250_000, budget=None):
    """Full-window search for each root candidate; never label bounds as exact values."""
    if type(depth) is not int or not 1 <= depth <= 8 or type(max_nodes) is not int or max_nodes < 1:
        raise ValueError('invalid complete-depth ranking budget')
    if adjudicate(position) is not None:
        raise ValueError('rankings require a nonterminal complete position')
    budget = budget if budget is not None else NodeBudget(max_nodes, math.inf)
    start = time.perf_counter()
    nodes = evaluations = 0
    rows = []

    def tick():
        nonlocal nodes
        if nodes >= max_nodes:
            raise SearchInterrupted('table_node_budget')
        budget.consume()
        nodes += 1

    def visit(p, remaining, alpha, beta, distance):
        nonlocal evaluations
        tick()
        moves = legal_moves(p)
        outcome = adjudicate(p, moves)
        if outcome is not None:
            value = 0. if not outcome.winner else (MATE - distance) * outcome.winner * p.side
            return value, ()
        if remaining == 0:
            evaluations += 1
            value = float(evaluator(p))
            if not math.isfinite(value) or not -1. <= value <= 1.:
                raise ValueError('evaluator must return finite utility in [-1,1]')
            return value, ()
        best, line = -math.inf, ()
        for move in ordered_moves(p, moves):
            child, child_line = visit(_play_legal(p, move), remaining - 1, -beta, -alpha, distance + 1)
            value = -child
            if value > best:
                best, line = value, (move, *child_line)
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return best, line

    try:
        tick()  # Root is a visited state, including when it immediately exhausts the budget.
        for move in ordered_moves(position, legal_moves(position)):
            value, line = visit(_play_legal(position, move), depth - 1, -math.inf, math.inf, 1)
            rows.append({'move': move.to_list(), 'value': -value,
                         'pv': [move.to_list(), *[m.to_list() for m in line]]})
    except SearchInterrupted as exc:
        return {'depth': depth, 'complete': False, 'stop_reason': str(exc), 'rows': [],
                'finished_root_moves': len(rows), 'chosen': None, 'value': None, 'best_moves': [],
                'nodes': nodes, 'evaluations': evaluations, 'seconds': time.perf_counter() - start}
    best = max(rows, key=lambda row: row['value'])
    return {'depth': depth, 'complete': True, 'stop_reason': 'full_depth', 'rows': rows,
            'finished_root_moves': len(rows), 'chosen': best['move'], 'value': best['value'],
            'best_moves': [row['move'] for row in rows if abs(row['value'] - best['value']) <= TOLERANCE],
            'nodes': nodes, 'evaluations': evaluations, 'seconds': time.perf_counter() - start}


def terminal_only(position):
    return 0.


def move_set(table):
    return {tuple(m) for m in table['best_moves']}


def move_value(table, move):
    return next(row['value'] for row in table['rows'] if row['move'] == move)


def horizon_result(value):
    return 'win' if value > MATE / 2 else 'loss' if value < -MATE / 2 else 'unresolved_or_draw'


def summarize(cases, tables):
    complete = {(t['case'], t['evaluator'], t['depth']): t for t in tables if t['complete']}
    original_rows, fixtures = [], []
    disagreement = Counter()
    mirrored = defaultdict(lambda: {'pairs': 0, 'disjoint_best_sets': 0, 'max_score_difference': 0.})
    for case in cases:
        identifier = case['id']
        if case['kind'] == 'fixture':
            for (case_id, label, depth), table in complete.items():
                if case_id == identifier and label != 'terminal-only':
                    values = [r['value'] for r in table['rows']]
                    fixtures.append({'case': identifier, 'evaluator': label, 'depth': depth,
                                     'required_depth': case['required_depth'], 'chosen': table['chosen'],
                                     'chosen_matches_expected': table['chosen'] in case['expected_moves'],
                                     'root_value_span': max(values) - min(values)})
        if case['mirrored']:
            continue
        for depth in (1, 2, 3, 4):
            hand = complete.get((identifier, 'handcrafted', depth))
            soft = complete.get((identifier, 'f1-h64-soft', depth))
            if case['kind'] == 'loss' and hand and soft:
                disagreement[f'depth{depth}_compared'] += 1
                disagreement[f'depth{depth}_disjoint'] += not bool(move_set(hand) & move_set(soft))
        for (case_id, label, depth), table in complete.items():
            other = complete.get((identifier + '-mirror', label, depth))
            if case_id != identifier or other is None:
                continue
            item = mirrored[f'{label}/depth{depth}']
            item['pairs'] += 1
            mapped_best = {tuple(mirror_move(m)) for m in table['best_moves']}
            item['disjoint_best_sets'] += not bool(mapped_best & move_set(other))
            item['max_score_difference'] = max(item['max_score_difference'],
                max(abs(r['value'] - move_value(other, mirror_move(r['move']))) for r in table['rows']))
        if case['kind'] != 'loss':
            continue
        saved = case['source_search']
        by_depth = {}
        for depth in (1, 2, 3, 4):
            table = complete.get((identifier, 'f1-h64-soft', depth))
            if table:
                by_depth[str(depth)] = {'chosen': table['chosen'],
                    'saved_move_is_best': tuple(saved['move']) in move_set(table),
                    'saved_move_value': move_value(table, saved['move']), 'best_value': table['value']}
        original = complete.get((identifier, 'f1-h64-soft', saved['completed_depth']))
        oracle = complete.get((identifier, 'terminal-only', 4))
        row = {'case': identifier, 'source': case['source'], 'ply': case['position']['ply'],
               'original_move': saved['move'], 'original_completed_depth': saved['completed_depth'],
               'original_score_error': None if original is None else abs(move_value(original, saved['move']) - saved['value']),
               'same_depth_move_is_best': None if original is None else tuple(saved['move']) in move_set(original),
               'soft_rankings': by_depth}
        if oracle:
            old_value = move_value(oracle, saved['move'])
            row.update({'saved_move_four_ply_result': horizon_result(old_value),
                        'all_moves_four_ply_loss': oracle['value'] < -MATE / 2,
                        'avoidable_four_ply_loss': old_value < -MATE / 2 and oracle['value'] >= -MATE / 2,
                        'four_ply_reference_best_moves': oracle['best_moves']})
        original_rows.append(row)
    counts = {'original_states': len(original_rows),
              'original_games': len({r['source']['id'] for r in original_rows}),
              'saved_depth_counts': dict(Counter(str(r['original_completed_depth']) for r in original_rows)),
              'same_depth_reproduced': sum(r['same_depth_move_is_best'] is True for r in original_rows),
              'max_saved_score_error': max((r['original_score_error'] for r in original_rows
                                           if r['original_score_error'] is not None), default=0.),
              'depth_one_changed_when_two_completed': sum(r['original_completed_depth'] == 1 and
                  '2' in r['soft_rankings'] and not r['soft_rankings']['2']['saved_move_is_best'] for r in original_rows),
              'avoidable_four_ply_losses': sum(r.get('avoidable_four_ply_loss', False) for r in original_rows),
              'already_four_ply_forced_losses': sum(r.get('all_moves_four_ply_loss', False) for r in original_rows)}
    for depth in (2, 3, 4):
        counts[f'saved_move_not_best_at_depth{depth}'] = sum(str(depth) in r['soft_rankings'] and
                    not r['soft_rankings'][str(depth)]['saved_move_is_best'] for r in original_rows)
    return {'counts': counts, 'same_depth_disagreement': dict(disagreement),
            'mirror_checks': dict(mirrored), 'original_states': original_rows, 'fixtures': fixtures}


def run(root: Path, protocol: Path):
    config = committed_config(root, protocol)
    _, exports = checked_inputs(root, config)
    output = root / config['output']
    if output.exists():
        raise ValueError('preserve existing decision diagnostics')
    cases = prepare_cases(root, config)
    models = load_evaluators(root, exports)
    models['terminal-only'] = terminal_only
    output.mkdir(parents=True)
    write_json(output / 'cases.json', {'schema': 'jungle-decision-cases-v1', 'cases': cases})
    start = time.perf_counter()
    budget = NodeBudget(config['max_total_nodes'], start + config['runtime_limit_seconds'])
    tables, exhausted = [], False
    with (output / 'tables.jsonl').open('w') as stream:
        for case in cases:
            jobs = [(label, depth) for label in config['evaluators'] for depth in config['depths']]
            jobs.append(('terminal-only', config['terminal_reference_depth']))
            if case['kind'] == 'fixture':
                jobs.extend((config['fixture_evaluator'], depth) for depth in config['depths'])
            for label, depth in jobs:
                table = {'case': case['id'], 'evaluator': label, **rank_moves(
                    Position.from_dict(case['position']), models[label], depth,
                    max_nodes=config['max_nodes_per_table'], budget=budget)}
                tables.append(table)
                stream.write(json.dumps(table, allow_nan=False) + '\n')
                stream.flush()
                if sum(p.stat().st_size for p in output.iterdir() if p.is_file()) > config['max_artifact_bytes']:
                    raise ValueError('artifact budget exceeded; preserve existing output')
                if table['stop_reason'] in ('time_budget', 'total_node_budget'):
                    exhausted = True
                    break
            print(json.dumps({'case': case['id'], 'tables': len(tables), 'nodes': budget.used,
                              'seconds': round(time.perf_counter() - start, 2)}), flush=True)
            if exhausted:
                break
    code_paths = [*sorted((root / 'src/jungle_nnue/engine').glob('*.py')),
                  *[root / 'src/jungle_nnue' / name for name in ('captures.py', 'features.py', 'inference.py')],
                  root / 'scripts/run_decision_diagnostic.py', root / 'scripts/verify_decision_diagnostic.py']
    expected_tables = sum(len(config['evaluators']) * len(config['depths']) + 1 +
                          (len(config['depths']) if case['kind'] == 'fixture' else 0) for case in cases)
    report = {'schema': 'jungle-fixed-depth-decision-result-v1',
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
              'git_dirty': False, 'protocol_path': protocol.relative_to(root).as_posix(),
              'protocol_sha256': sha256_file(protocol), 'protocol': config,
              'code_sha256': {p.relative_to(root).as_posix(): sha256_file(p) for p in code_paths},
              'cases_path': (output / 'cases.json').relative_to(root).as_posix(),
              'cases_sha256': sha256_file(output / 'cases.json'),
              'tables_path': (output / 'tables.jsonl').relative_to(root).as_posix(),
              'tables_sha256': sha256_file(output / 'tables.jsonl'),
              'cases': len(cases), 'expected_tables': expected_tables, 'tables': len(tables),
              'complete_tables': sum(t['complete'] for t in tables),
              'complete': len(tables) == expected_tables and all(t['complete'] for t in tables),
              'nodes': budget.used, 'seconds': time.perf_counter() - start,
              'python': platform.python_version(), 'platform': platform.platform(),
              'summary': summarize(cases, tables), 'new_training': False, 'new_games': False,
              'old_d_e_opened': False,
              'scope': 'observed-loss development states; exact finite-depth rankings, not optimal global values or new strength confirmation'}
    write_json(output / 'result.json', report)
    for _ in range(5):
        size = sum(p.stat().st_size for p in output.iterdir() if p.is_file())
        if size == report.get('artifact_bytes'):
            break
        report['artifact_bytes'] = size
        write_json(output / 'result.json', report)
    if report['artifact_bytes'] > config['max_artifact_bytes']:
        raise ValueError('final evidence exceeds artifact budget')
    return report
