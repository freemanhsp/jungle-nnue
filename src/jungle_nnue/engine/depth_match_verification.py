"""Independent opening, state, depth acceptance, PV and terminal-proof audit."""

from collections import Counter
import json
import math
from pathlib import Path
import random
import time

from ..data.development import sha256_file
from .decision_verification import TerminalProof, check_table
from .diagnostic import load_evaluators
from .rules import Position
from .search import MATE
from .verification import digest, independent_moves, independent_outcome, independent_play, replay

SOFT = 'f1-h64-soft'
HAND = 'handcrafted'
NAMES = ('shallow-shallow', 'deep-shallow', 'shallow-deep', 'deep-deep')


def audit_turn(p, turn, label, tier, configured, evaluator, proof, expected_move=None):
    s = turn['search']
    d, value = s['completed_depth'], s['value']
    if (turn['ply_before'] != p['ply'] or turn['side'] != p['side'] or turn['evaluator'] != label or
            expected_move is not None and s['move'] != expected_move or
            not 0 < d <= configured['max_depth'] or
            not 0 <= s['evaluations'] <= s['nodes'] <= configured['max_nodes'] or
            value is None or not math.isfinite(value) or
            not math.isfinite(s['seconds']) or s['seconds'] < 0):
        raise ValueError('search state/move/statistics inconsistent')
    if tier == 'deep':
        if d < 4 and not (s['stop_reason'] == 'proven_win' and MATE - d <= value <= MATE - 1):
            raise ValueError('deep move lacks a completed depth or proven win')
    if 'tier' in turn:
        limits = turn['limits']
        if (turn['tier'] != tier or turn['position_sha256'] != digest(p) or
                limits['max_depth'] != configured['max_depth'] or
                not s['nodes'] <= limits['max_nodes'] <= configured['max_nodes'] or
                not math.isfinite(limits['time_limit']) or limits['time_limit'] <= 0 or
                'time_limit' in configured and limits['time_limit'] > configured['time_limit']):
            raise ValueError('turn was attached to wrong tier/state/budget')
    pv = s['pv']
    if not pv or pv[0] != s['move'] or len(pv) > d:
        raise ValueError('PV length or first move differs')
    q = p
    for move in pv:
        q = independent_play(q, move)
    end = independent_outcome(q)
    if end is None and len(pv) != d:
        raise ValueError('PV did not complete its reported depth')
    leaf = ((0. if not end['winner'] else (MATE - len(pv)) * end['winner'] * q['side'])
            if end is not None else evaluator(Position.from_dict(q)))
    error = abs(value - (-1) ** len(pv) * leaf)
    if error > 1e-12:
        raise ValueError('PV leaf score differs')
    proven = 0
    if abs(value) > MATE / 2:
        winner = p['side'] if value > 0 else -p['side']
        child = independent_play(p, s['move'])
        if not proof.can_force(child, winner, d - 1):
            raise ValueError('chosen move terminal claim lacks independent AND/OR proof')
        proven = 1
    if s['stop_reason'] == 'proven_win' and value < MATE - d:
        raise ValueError('early proven-win flag has no mate value')
    return {'pv_moves': len(pv), 'terminal_proofs': proven, 'score_error': error}


def independent_summaries(items):
    def score(g):
        if not g['complete']: return None
        winner = g['result']['winner']
        if winner == 0: return .5
        winning_label = g['black'] if winner == 1 else g['white']
        return 1. if winning_label == SOFT else 0.

    conditions = {}
    for name in NAMES:
        gs = [g for g in items if g['condition'] == name]
        scores = [score(g) for g in gs if g['complete']]
        conditions[name] = {'recorded': len(gs), 'complete': len(scores),
            'wins': sum(s == 1 for s in scores), 'draws': sum(s == .5 for s in scores),
            'losses': sum(s == 0 for s in scores), 'score': sum(scores),
            'score_fraction': sum(scores) / len(scores) if scores else None,
            'plies': sum(g['plies_played'] for g in gs), 'nodes': sum(g['nodes'] for g in gs),
            'seconds': sum(g['seconds'] for g in gs),
            'board_side_repeats': sum(g['board_side_repeats'] for g in gs),
            'terminal_reasons': dict(Counter(g['result']['reason'] for g in gs if g['complete']))}
    by_key = {(g['condition'], g['opening_index'], g['swap']): g for g in items}
    changes = {}
    comparisons = (('deepen_f1_hand_shallow', NAMES[0], NAMES[1]),
                   ('deepen_f1_hand_deep', NAMES[2], NAMES[3]),
                   ('deepen_hand_f1_shallow', NAMES[0], NAMES[2]),
                   ('deepen_hand_f1_deep', NAMES[1], NAMES[3]))
    for key, before, after in comparisons:
        rows = []
        for opening in range(4):
            for swap in (0, 1):
                a, b = by_key.get((before, opening, swap)), by_key.get((after, opening, swap))
                sa, sb = score(a) if a else None, score(b) if b else None
                rows.append({'opening': opening, 'swap': swap, 'before': sa, 'after': sb,
                             'difference': None if sa is None or sb is None else sb - sa})
        differences = [r['difference'] for r in rows if r['difference'] is not None]
        changes[key] = {'rows': rows, 'complete_pairs': len(differences),
                       'total_score_change': sum(differences),
                       'mean_score_change': sum(differences) / len(differences) if differences else None}
    return {'conditions': conditions, 'paired_changes': changes}


def independent_threats(records):
    cases = []
    for item, record, states in records:
        hits = []
        offset = record['opening_plies']
        for i, turn in enumerate(record['turns']):
            p = states[offset + i]
            if turn['evaluator'] != SOFT: continue
            den = 59 if p['side'] == 1 else 3
            enemies = [j for j, piece in enumerate(p['board']) if piece * p['side'] < 0]
            if any(abs(j % 7 - den % 7) + abs(j // 7 - den // 7) <= 2 for j in enemies):
                hits.append(i)
        if not hits: continue
        for i in sorted({hits[0], hits[-1]}):
            index = offset + i
            p = states[index]
            history = {'schema': 'jungle-game-v1', 'initial': states[0],
                       'moves': record['log']['moves'][:index], 'final': p, 'result': None}
            cases.append({'id': item['id'] + f'-turn{i}', 'kind': 'threat',
                'condition': item['condition'], 'reused': item['reused'],
                'source': {k: item[k] for k in ('id', 'path', 'sha256')}, 'turn_index': i,
                'position': p, 'position_sha256': digest(p), 'history': history,
                'chosen': record['turns'][i]['search']['move']})
    return cases


def independent_threat_summary(cases, tables):
    rows = []
    complete = {t['case']: t for t in tables if t['complete']}
    for case in cases:
        if case['id'] not in complete: continue
        t = complete[case['id']]
        values = [r['value'] for r in t['rows']]
        chosen = next(r['value'] for r in t['rows'] if r['move'] == case['chosen'])
        loss, all_loss = chosen < -MATE / 2, all(v < -MATE / 2 for v in values)
        rows.append({'case': case['id'], 'condition': case['condition'], 'chosen': case['chosen'],
                     'chosen_value': chosen, 'best_value': max(values), 'chosen_forced_loss': loss,
                     'already_forced_loss': all_loss, 'avoidable_forced_loss': loss and not all_loss,
                     'bounded_avoiding_moves': [r['move'] for r in t['rows'] if r['value'] >= -MATE / 2]})
    groups = {}
    for name in NAMES:
        rs = [r for r in rows if r['condition'] == name]
        groups[name] = {'selected': sum(c['condition'] == name for c in cases), 'checked': len(rs),
                       'avoidable_forced_losses': sum(r['avoidable_forced_loss'] for r in rs),
                       'already_forced_losses': sum(r['already_forced_loss'] for r in rs)}
    return {'selected_cases': len(cases), 'checked_cases': len(rows), 'rows': rows, 'by_condition': groups}


def verify(root: Path, run_path: Path, output: Path):
    if output.exists(): raise ValueError('preserve previous verification')
    start = time.perf_counter()
    report = json.loads((run_path / 'result.json').read_text())
    config = report['protocol']
    deadline = start + config['verification_limit_seconds']
    if (sha256_file(root / report['protocol_path']) != report['protocol_sha256'] or
            json.loads((root / report['protocol_path']).read_text()) != config):
        raise ValueError('protocol changed')
    for path, expected in report['code_sha256'].items():
        if sha256_file(root / path) != expected: raise ValueError('run implementation changed')
    for item in config['inputs'].values():
        if sha256_file(root / item['path']) != item['sha256']: raise ValueError('input changed')
    source = json.loads((root / config['inputs']['source_result']['path']).read_text())
    old_games = {g['id']: g for g in source['games'] if g['pair'] == [HAND, SOFT]}
    if (config['conditions'] != list(NAMES) or config['settings']['shallow'] != source['protocol']['search'] or
            config['reused_games'] != [{k: g[k] for k in ('id', 'path', 'sha256')} for g in old_games.values()]):
        raise ValueError('original shallow control changed')
    models = load_evaluators(root, json.loads((root / config['inputs']['exports']['path']).read_text()))
    openings = json.loads((root / config['inputs']['openings']['path']).read_text())['games']
    for i, opening in enumerate(openings):
        states = replay(opening)
        rng = random.Random(31415 + i)
        p = states[0]
        for q in states[1:]:
            p = independent_play(p, rng.choice(independent_moves(p)))
            if p != q: raise ValueError('opening RNG recipe changed')
        if len(states) - 1 != [0, 4, 8, 12][i]: raise ValueError('opening length changed')
    inventory = [f'{c}-opening{i}-swap{s}' for c in NAMES for i in range(4) for s in (0, 1)]
    actual_ids = [g['id'] for g in report['games']]
    if actual_ids != inventory[:len(actual_ids)] or report['complete'] != (len(actual_ids) == 32 and
            all(g['complete'] for g in report['games'])):
        raise ValueError('condition inventory or completion claim differs')
    checked_items, records = [], []
    totals = Counter()
    maximum = 0.
    for item in report['games']:
        if time.perf_counter() >= deadline: raise ValueError('verification time budget exceeded')
        if sha256_file(root / item['path']) != item['sha256']: raise ValueError('game changed')
        record = json.loads((root / item['path']).read_text())
        name, swap, oi = item['condition'], item['swap'], item['opening_index']
        black, white = (SOFT, HAND) if swap else (HAND, SOFT)
        tiers = {SOFT: 'deep' if name.startswith('deep-') else 'shallow',
                 HAND: 'deep' if name.endswith('-deep') else 'shallow'}
        if (item['id'] != f'{name}-opening{oi}-swap{swap}' or item['black'] != black or
                item['white'] != white or record['black'] != black or record['white'] != white or
                item['record_id'] != record['id'] or record['opening_index'] != oi):
            raise ValueError('condition/color/record binding differs')
        if item['reused']:
            old = old_games[f'pair1-opening{oi}-swap{swap}']
            if name != NAMES[0] or any(item[k] != old[k] for k in ('path', 'sha256')):
                raise ValueError('reused control is not the bound original game')
        elif (name == NAMES[0] or record['condition'] != name or record['swap'] != swap or
                record['tiers'] != tiers or Path(item['path']).parent != Path(config['output'])):
            raise ValueError('new game belongs to wrong condition or directory')
        states = replay(record['log'])
        opening = openings[oi]
        offset = len(opening['moves'])
        if (record['opening_plies'] != offset or record['log']['initial'] != opening['initial'] or
                record['log']['moves'][:offset] != opening['moves'] or
                states[offset] != opening['final'] or record['opening_sha256'] != digest(states[offset]) or
                len(states) - 1 - offset != len(record['turns'])):
            raise ValueError('game/opening/turn boundaries differ')
        proof = TerminalProof(deadline)
        for i, turn in enumerate(record['turns']):
            p = states[offset + i]
            label = black if p['side'] == 1 else white
            audit = audit_turn(p, turn, label, tiers[label], config['settings'][tiers[label]], models[label], proof,
                               record['log']['moves'][offset + i]['move'])
            totals['turns'] += 1
            totals['pv_moves'] += audit['pv_moves']
            totals['terminal_proofs'] += audit['terminal_proofs']
            maximum = max(maximum, audit['score_error'])
        totals['proof_states'] += proof.states
        rejected = record.get('rejected_search')
        if rejected is not None:
            p = states[-1]
            if (record['complete'] or rejected['position_sha256'] != digest(p) or
                    rejected['side'] != p['side'] or rejected['ply_before'] != p['ply'] or
                    len(record['turns']) != len(states) - 1 - offset):
                raise ValueError('rejected search was played or attached to wrong state')
            s = rejected['search']
            if record['stop_reason'] == 'deep_search_incomplete' and (s['completed_depth'] == 4 or
                    s['stop_reason'] == 'proven_win' and s['value'] is not None and
                    MATE - s['completed_depth'] <= s['value'] <= MATE - 1):
                raise ValueError('valid deep search was mislabeled as rejected')
        repeats = sum(n - 1 for n in Counter((tuple(p['board']), p['side']) for p in states).values())
        result = independent_outcome(states[-1])
        computed = {**item, 'complete': result is not None, 'result': result,
            'plies_played': len(record['turns']), 'nodes': sum(t['search']['nodes'] for t in record['turns']),
            'seconds': sum(t['search']['seconds'] for t in record['turns']),
            'rejected_nodes': rejected['search']['nodes'] if rejected else 0, 'board_side_repeats': repeats,
            'completed_depth_counts': dict(Counter(str(t['search']['completed_depth']) for t in record['turns']))}
        if computed != item or record['complete'] != (result is not None) or repeats != record['board_side_repeats']:
            raise ValueError('saved game summary differs from replay')
        checked_items.append(computed)
        records.append((item, record, states))
    new_nodes = sum(g['nodes'] + g['rejected_nodes'] for g in checked_items if not g['reused'])
    if (new_nodes != report['new_nodes'] or new_nodes > config['max_total_nodes'] or
            report['new_games'] != sum(not g['reused'] for g in checked_items) or report['reused_games'] != 8 or
            independent_summaries(checked_items) != report['summary']):
        raise ValueError('resource/comparison summary differs')
    for key in ('cases', 'tables'):
        if sha256_file(root / report[key]['path']) != report[key]['sha256']: raise ValueError('diagnostic changed')
    cases = json.loads((root / report['cases']['path']).read_text())['cases']
    if cases != independent_threats(records) or len(cases) > config['diagnostic']['max_cases']:
        raise ValueError('threat selection/history differs from predeclared rule')
    tables = json.loads((root / report['tables']['path']).read_text())['tables']
    if [t['case'] for t in tables] != [c['id'] for c in cases[:len(tables)]]:
        raise ValueError('threat table inventory differs')
    for c, t in zip(cases, tables):
        if t['evaluator'] != 'terminal-only' or t['depth'] != 4:
            raise ValueError('threat oracle condition changed')
        a = check_table(c, t, lambda _: 0., deadline)
        totals['threat_pv_moves'] += a['pv_moves']
        totals['threat_oracle_candidates'] += a['oracle_moves']
        totals['threat_proof_states'] += a['proof_states']
        maximum = max(maximum, a['max_score_error'])
    complete = len(tables) == len(cases) and all(t['complete'] for t in tables)
    if (report['diagnostic']['complete'] != complete or
            sum(t['nodes'] for t in tables) != report['diagnostic']['nodes'] or
            report['diagnostic']['nodes'] > config['diagnostic']['max_total_nodes'] or
            any(t['nodes'] > config['diagnostic']['max_nodes_per_table'] for t in tables) or
            independent_threat_summary(cases, tables) != report['diagnostic']['summary']):
        raise ValueError('threat summary or resource bound differs')
    result = {'schema': 'jungle-depth-match-independent-verification-v1',
        'result_sha256': sha256_file(run_path / 'result.json'), 'games_checked': len(records),
        'new_games': report['new_games'], 'reused_games': 8, 'complete': report['complete'],
        'checks': dict(totals), 'max_score_error': maximum, 'new_nodes': new_nodes,
        'summary': report['summary'], 'diagnostic_complete': complete,
        'diagnostic_summary': report['diagnostic']['summary'], 'seconds': time.perf_counter() - start,
        'new_training': False, 'old_d_e_opened': False,
        'scope': 'independent all-target replay/PV/AND-OR proofs/condition and summary audit; not exhaustive all-game minimax'}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result
