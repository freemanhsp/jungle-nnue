"""Frozen 2x2 search-depth games with strict deep-move acceptance and bounded diagnostics."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess
import time

from ..captures import DENS
from ..data.development import sha256_file
from ..data.supervision_study import committed_config
from .decision_diagnostic import NodeBudget, rank_moves, terminal_only, write_json
from .diagnostic import load_evaluators, position_repeats
from .game import Game, position_hash
from .rules import Position, adjudicate, legal_moves
from .search import MATE, search

SOFT = 'f1-h64-soft'
HAND = 'handcrafted'
CONDITIONS = (('shallow-shallow', 'shallow', 'shallow'),
              ('deep-shallow', 'deep', 'shallow'),
              ('shallow-deep', 'shallow', 'deep'),
              ('deep-deep', 'deep', 'deep'))


def deep_accepted(result, target=4):
    s = result.to_dict() if hasattr(result, 'to_dict') else result
    d, value = s['completed_depth'], s['value']
    return (s['move'] is not None and value is not None and math.isfinite(value) and
            (d == target or (0 < d < target and s['stop_reason'] == 'proven_win' and
                            MATE - d <= value <= MATE - 1)))


def assignments(condition, swap):
    tiers = next((f, h) for name, f, h in CONDITIONS if name == condition)
    black, white = (SOFT, HAND) if swap else (HAND, SOFT)
    return black, white, {SOFT: tiers[0], HAND: tiers[1]}


def checked_inputs(root, config):
    if (config['schema'] != 'jungle-search-depth-match-protocol-v1' or
            config['conditions'] != [name for name, _, _ in CONDITIONS] or
            config['settings']['shallow'] != {'max_depth': 3, 'max_nodes': 192} or
            config['settings']['deep']['max_depth'] != 4 or
            config['threat_selection'] != 'first_last_soft_enemy_manhattan_le2'):
        raise ValueError('unsupported frozen depth comparison')
    for item in config['inputs'].values():
        if sha256_file(root / item['path']) != item['sha256']:
            raise ValueError('frozen input changed: ' + item['path'])
    old = json.loads((root / config['inputs']['source_result']['path']).read_text())
    earlier = json.loads((root / config['inputs']['decision_result']['path']).read_text())
    for record in (old, earlier):
        for path, expected in record['code_sha256'].items():
            if sha256_file(root / path) != expected:
                raise ValueError('preserve frozen rules/search/evaluators: ' + path)
    expected = [{k: g[k] for k in ('id', 'path', 'sha256')} for g in old['games']
                if g['pair'] == [HAND, SOFT]]
    if config['reused_games'] != expected or len(expected) != 8:
        raise ValueError('reuse exactly the original eight shallow games')
    for item in expected:
        if sha256_file(root / item['path']) != item['sha256']:
            raise ValueError('reused game changed')
    openings = json.loads((root / config['inputs']['openings']['path']).read_text())['games']
    if (len(openings) != 4 or old['protocol']['opening_lengths'] != [0, 4, 8, 12] or
            old['protocol']['opening_seed'] != 31415 or old['protocol']['search'] != config['settings']['shallow'] or
            sha256_file(root / config['inputs']['openings']['path']) != old['openings_sha256']):
        raise ValueError('original opening/search recipe differs')
    exports = json.loads((root / config['inputs']['exports']['path']).read_text())
    if exports != json.loads((root / 'docs/experiments/rules-search-baseline/exports.json').read_text()):
        raise ValueError('exports differ from verified frozen evidence')
    return openings, exports


@dataclass
class MatchBudget:
    nodes: int
    deadline: float
    used: int = 0


def play_depth_match(opening, condition, swap, evaluators, settings, budget, checkpoint=None):
    game = Game.replay(opening)
    black, white, tiers = assignments(condition, swap)
    turns = []
    rejected = None
    reason = None

    def record():
        return {'schema': 'jungle-depth-game-v1', 'condition': condition, 'swap': swap,
                'black': black, 'white': white, 'tiers': tiers, 'opening_plies': len(opening['moves']),
                'opening_sha256': position_hash(Position.from_dict(opening['final'])),
                'log': game.to_dict(), 'turns': turns, 'complete': adjudicate(game.position) is not None,
                'rejected_search': rejected, 'stop_reason': reason,
                'board_side_repeats': position_repeats(game)}

    while adjudicate(game.position) is None:
        remaining = budget.deadline - time.perf_counter()
        if remaining <= 0 or budget.used >= budget.nodes:
            reason = 'batch_time_budget' if remaining <= 0 else 'batch_node_budget'
            break
        p = game.position
        label = black if p.side == 1 else white
        tier = tiers[label]
        limits = {**settings[tier]}
        limits['max_nodes'] = min(limits['max_nodes'], budget.nodes - budget.used)
        limits['time_limit'] = min(limits.get('time_limit', remaining), remaining)
        result = search(p, evaluators[label], **limits)
        budget.used += result.nodes
        turn = {'ply_before': p.ply, 'side': p.side, 'evaluator': label, 'tier': tier,
                'position_sha256': position_hash(p), 'limits': limits, 'search': result.to_dict()}
        if tier == 'deep' and not deep_accepted(result, settings[tier]['max_depth']):
            rejected = turn
            reason = 'deep_search_incomplete'
            break
        if result.completed_depth == 0:
            rejected = turn
            reason = 'no_completed_iteration'
            break
        if result.move not in legal_moves(p):
            raise ValueError('search returned illegal move')
        turns.append(turn)
        game.push(result.move)
        if checkpoint is not None and len(turns) % 20 == 0:
            checkpoint(record())
    return record()


def game_item(root, path, record, identifier, condition, swap, opening_index, reused):
    return {'id': identifier, 'record_id': record.get('id', identifier), 'condition': condition,
            'swap': swap, 'opening_index': opening_index, 'reused': reused,
            'path': path.relative_to(root).as_posix(), 'sha256': sha256_file(path),
            'black': record['black'], 'white': record['white'], 'complete': record['complete'],
            'result': record['log']['result'], 'plies_played': len(record['turns']),
            'nodes': sum(t['search']['nodes'] for t in record['turns']),
            'seconds': sum(t['search']['seconds'] for t in record['turns']),
            'rejected_nodes': (record.get('rejected_search') or {}).get('search', {}).get('nodes', 0),
            'board_side_repeats': record['board_side_repeats'],
            'completed_depth_counts': dict(Counter(str(t['search']['completed_depth']) for t in record['turns']))}


def soft_score(item):
    if not item['complete']:
        return None
    winner = item['result']['winner']
    return .5 if winner == 0 else float((item['black'] == SOFT) == (winner == 1))


def summarize_games(games):
    conditions = {}
    for name, _, _ in CONDITIONS:
        rows = [g for g in games if g['condition'] == name]
        scored = [soft_score(g) for g in rows if g['complete']]
        conditions[name] = {'recorded': len(rows), 'complete': len(scored),
            'wins': scored.count(1.), 'draws': scored.count(.5), 'losses': scored.count(0.),
            'score': sum(scored), 'score_fraction': sum(scored) / len(scored) if scored else None,
            'plies': sum(g['plies_played'] for g in rows), 'nodes': sum(g['nodes'] for g in rows),
            'seconds': sum(g['seconds'] for g in rows),
            'board_side_repeats': sum(g['board_side_repeats'] for g in rows),
            'terminal_reasons': dict(Counter(g['result']['reason'] for g in rows if g['complete']))}
    lookup = {(g['condition'], g['opening_index'], g['swap']): g for g in games}
    paired = {}
    for name, before, after in (('deepen_f1_hand_shallow', 'shallow-shallow', 'deep-shallow'),
                                ('deepen_f1_hand_deep', 'shallow-deep', 'deep-deep'),
                                ('deepen_hand_f1_shallow', 'shallow-shallow', 'shallow-deep'),
                                ('deepen_hand_f1_deep', 'deep-shallow', 'deep-deep')):
        rows = []
        for opening in range(4):
            for swap in (0, 1):
                a, b = lookup.get((before, opening, swap)), lookup.get((after, opening, swap))
                sa, sb = soft_score(a) if a else None, soft_score(b) if b else None
                rows.append({'opening': opening, 'swap': swap, 'before': sa, 'after': sb,
                             'difference': sb - sa if sa is not None and sb is not None else None})
        values = [r['difference'] for r in rows if r['difference'] is not None]
        paired[name] = {'rows': rows, 'complete_pairs': len(values),
                        'total_score_change': sum(values),
                        'mean_score_change': sum(values) / len(values) if values else None}
    return {'conditions': conditions, 'paired_changes': paired}


def threat_cases(root, games):
    cases = []
    for item in games:
        record = json.loads((root / item['path']).read_text())
        game = Game.replay(record['log'])
        offset = record['opening_plies']
        selected = []
        for index, turn in enumerate(record['turns']):
            p = game.positions[offset + index]
            den = DENS[p.side]
            if turn['evaluator'] == SOFT and any(piece * p.side < 0 and
                    abs(square % 7 - den % 7) + abs(square // 7 - den // 7) <= 2
                    for square, piece in enumerate(p.board)):
                selected.append(index)
        for index in sorted(set(selected[:1] + selected[-1:])):
            state_index = offset + index
            p = game.positions[state_index]
            cases.append({'id': item['id'] + f'-turn{index}', 'kind': 'threat',
                'condition': item['condition'], 'reused': item['reused'],
                'source': {k: item[k] for k in ('id', 'path', 'sha256')}, 'turn_index': index,
                'position': p.to_dict(), 'position_sha256': position_hash(p),
                'history': {**record['log'], 'moves': record['log']['moves'][:state_index],
                            'final': p.to_dict(), 'result': None},
                'chosen': record['turns'][index]['search']['move']})
    return cases


def summarize_threats(cases, tables):
    table_map = {t['case']: t for t in tables if t['complete']}
    rows = []
    for c in cases:
        t = table_map.get(c['id'])
        if t is None:
            continue
        values = {tuple(r['move']): r['value'] for r in t['rows']}
        v = values[tuple(c['chosen'])]
        loss = v < -MATE / 2
        forced = max(values.values()) < -MATE / 2
        rows.append({'case': c['id'], 'condition': c['condition'], 'chosen': c['chosen'],
                     'chosen_value': v, 'best_value': max(values.values()),
                     'chosen_forced_loss': loss, 'already_forced_loss': forced,
                     'avoidable_forced_loss': loss and not forced,
                     'bounded_avoiding_moves': [list(m) for m, value in values.items() if value >= -MATE / 2]})
    return {'selected_cases': len(cases), 'checked_cases': len(rows), 'rows': rows,
            'by_condition': {name: {'selected': sum(c['condition'] == name for c in cases),
                'checked': sum(r['condition'] == name for r in rows),
                'avoidable_forced_losses': sum(r['avoidable_forced_loss'] for r in rows if r['condition'] == name),
                'already_forced_losses': sum(r['already_forced_loss'] for r in rows if r['condition'] == name)}
                for name, _, _ in CONDITIONS}}


def run(root: Path, protocol: Path):
    config = committed_config(root, protocol)
    openings, exports = checked_inputs(root, config)
    output = root / config['output']
    if output.exists():
        raise ValueError('preserve previous depth-match run')
    models = load_evaluators(root, exports)
    output.mkdir(parents=True)
    start = time.perf_counter()
    budget = MatchBudget(config['max_total_nodes'], start + config['runtime_limit_seconds'])
    games = []
    for item in config['reused_games']:
        record = json.loads((root / item['path']).read_text())
        swap = int(item['id'].rsplit('swap', 1)[1])
        opening_index = record['opening_index']
        identifier = f'shallow-shallow-opening{opening_index}-swap{swap}'
        games.append(game_item(root, root / item['path'], record, identifier, 'shallow-shallow',
                               swap, opening_index, True))
    abort = None
    for condition, _, _ in CONDITIONS[1:]:
        for opening_index, opening in enumerate(openings):
            for swap in (0, 1):
                identifier = f'{condition}-opening{opening_index}-swap{swap}'
                path = output / (identifier + '.json')

                def checkpoint(record):
                    write_json(path, {**record, 'id': identifier, 'opening_index': opening_index})
                    print(json.dumps({'game': identifier, 'turns': len(record['turns']),
                                      'batch_seconds': round(time.perf_counter() - start, 2)}), flush=True)

                record = play_depth_match(opening, condition, swap, models, config['settings'], budget, checkpoint)
                record.update({'id': identifier, 'opening_index': opening_index})
                write_json(path, record)
                games.append(game_item(root, path, record, identifier, condition, swap, opening_index, False))
                print(json.dumps({'game': identifier, 'complete': record['complete'],
                                  'plies': len(record['turns']), 'result': record['log']['result']}), flush=True)
                write_json(output / 'progress.json', {'games': games, 'new_nodes': budget.used,
                                                      'seconds': time.perf_counter() - start})
                size = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
                if not record['complete'] or size > config['max_artifact_bytes']:
                    abort = record['stop_reason'] or 'artifact_budget'
                    break
            if abort: break
        if abort: break
    match_seconds = time.perf_counter() - start
    cases = threat_cases(root, games)
    if len(cases) > config['diagnostic']['max_cases']:
        raise ValueError('threat sample exceeds predeclared bound')
    write_json(output / 'cases.json', {'schema': 'jungle-depth-threat-cases-v1', 'cases': cases})
    diagnostic_start = time.perf_counter()
    diagnostic_budget = NodeBudget(config['diagnostic']['max_total_nodes'],
                                    diagnostic_start + config['diagnostic']['runtime_limit_seconds'])
    tables = []
    write_json(output / 'tables.json', {'schema': 'jungle-depth-threat-tables-v1', 'tables': tables})
    for case in cases:
        table = rank_moves(Position.from_dict(case['position']), terminal_only, config['diagnostic']['depth'],
                           max_nodes=config['diagnostic']['max_nodes_per_table'], budget=diagnostic_budget)
        tables.append({'case': case['id'], 'evaluator': 'terminal-only', **table})
        write_json(output / 'tables.json', {'schema': 'jungle-depth-threat-tables-v1', 'tables': tables})
        if not table['complete']: break
    code = [*sorted((root / 'src/jungle_nnue/engine').glob('*.py')),
            root / 'scripts/run_depth_matches.py', root / 'scripts/verify_depth_matches.py']
    report = {'schema': 'jungle-search-depth-match-result-v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'protocol_path': protocol.relative_to(root).as_posix(), 'protocol_sha256': sha256_file(protocol),
        'protocol': config, 'code_sha256': {p.relative_to(root).as_posix(): sha256_file(p) for p in code},
        'python': platform.python_version(), 'platform': platform.platform(),
        'games': games, 'expected_games': 32, 'complete': not abort and len(games) == 32,
        'abort_reason': abort, 'new_games': sum(not g['reused'] for g in games), 'reused_games': 8,
        'new_nodes': budget.used, 'match_seconds': match_seconds, 'summary': summarize_games(games),
        'diagnostic': {'complete': len(tables) == len(cases) and all(t['complete'] for t in tables),
            'nodes': diagnostic_budget.used, 'seconds': time.perf_counter() - diagnostic_start,
            'summary': summarize_threats(cases, tables)},
        'cases': {'path': (output / 'cases.json').relative_to(root).as_posix(),
                  'sha256': sha256_file(output / 'cases.json')},
        'tables': {'path': (output / 'tables.json').relative_to(root).as_posix(),
                   'sha256': sha256_file(output / 'tables.json')},
        'new_training': False, 'old_d_e_opened': False,
        'scope': 'deterministic related development openings, descriptive search-depth comparison'}
    write_json(output / 'result.json', report)
    report['artifact_bytes'] = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    for _ in range(4):
        write_json(output / 'result.json', report)
        size = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        if size == report['artifact_bytes']: break
        report['artifact_bytes'] = size
    if report['artifact_bytes'] > config['max_artifact_bytes']:
        raise ValueError('artifact budget exceeded; preserve evidence')
    return report
