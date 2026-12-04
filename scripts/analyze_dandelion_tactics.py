"""Post-hoc rules/events and frozen forward values; no teacher or engine search."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
pre.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
selected, _ = pre.parse_known_args()
ROOT = selected.root.expanduser().resolve()
sys.path.insert(0, str(ROOT / 'src'))
from jungle_nnue.capacity_restart_matches import WideF1Evaluator
from jungle_nnue.data.development import sha256_file
from jungle_nnue.engine.rules import Position
from jungle_nnue.engine.search import MATE
from jungle_nnue.engine.verification import independent_moves, independent_outcome, independent_play, replay
from jungle_nnue.leaf_transfer_matches import FastEvaluator

RIVER = {y * 7 + x for y in (3, 4, 5) for x in (1, 2, 4, 5)}
TRAPS = {1: {52, 58, 60}, -1: {10, 2, 4}}
DENS = {1: 59, -1: 3}


def bound(root, item):
    path = root / item['path']
    if sha256_file(path) != item['sha256']:
        raise ValueError('bound input changed: ' + item['path'])
    return path


def coordinate(square):
    return chr(65 + square % 7) + str(9 - square // 7)


def targets(p, attacker):
    if independent_outcome(p) is not None:
        return {}
    q = {**p, 'side': attacker}
    result = {}
    for source, target in independent_moves(q):
        if p['board'][target] * attacker < 0:
            result.setdefault(target, []).append([source, target])
    return result


def den_entries(p, attacker):
    if independent_outcome(p) is not None:
        return []
    return [list(m) for m in independent_moves({**p, 'side': attacker}) if m[1] == DENS[-attacker]]


def utility(model, p, side):
    outcome = independent_outcome(p)
    if outcome:
        return 0. if outcome['winner'] == 0 else (1. if outcome['winner'] == side else -1.)
    return float(model(Position.from_dict(p))) * p['side'] * side


def analyze(root, output, seconds):
    tick = time.perf_counter(); deadline = tick + seconds
    base = root / 'artifacts/runs/dandelion-matches/v1'
    if output.exists() or (base / 'RUNNING').exists():
        raise ValueError('preserve prior analysis / wait for run stop')
    source = base / 'result.json'; report = json.loads(source.read_text())
    verification = json.loads((base / 'verification.json').read_text())
    if (verification['result_sha256'] != sha256_file(source)
            or not verification.get('verified_saved_records', verification['complete'])):
        raise ValueError('require matching saved-result verification')
    protocol = root / 'configs/experiments/dandelion-matches-v1.json'
    cfg = json.loads(protocol.read_text())
    if sha256_file(protocol) != report['protocol_sha256'] or verification['protocol_sha256'] != report['protocol_sha256']:
        raise ValueError('analysis protocol differs from frozen match verification')
    models = {}; counts = {}; games = []; captures = []; escapes = []; den_cases = []; special = []; max_error = 0.
    def model_for(name):
        if name not in models:
            item = cfg['players'][name]
            doc = json.loads(bound(root, item).read_text())
            cls = WideF1Evaluator if item['spec']['kind'] == 'f1' else FastEvaluator
            models[name] = cls(doc, item['spec'], item['binding'])
        return models[name]
    for item in report['games']:
        if not item['complete']:
            continue
        if time.perf_counter() >= deadline:
            raise ValueError('tactical analysis budget exceeded; no partial aggregate published')
        record = json.loads(bound(root, item).read_text()); states = replay(record['log'])
        label = item['condition']; c = counts.setdefault(label, Counter()); side = 1 if item['swap'] == 0 else -1
        local = Counter(); c['games'] += 1; model = model_for(item['student'])
        for index, turn in enumerate(record['turns'], 16):
            if time.perf_counter() >= deadline:
                raise ValueError('tactical analysis budget exceeded; no partial aggregate published')
            p = states[index]; q = states[index + 1]; source_square, dest = record['log']['moves'][index]['move']
            actor = 'student' if p['side'] == side else 'teacher'; piece = p['board'][source_square]; victim = p['board'][dest]
            prefix = {'game': item['id'], 'condition': label, 'seed': item['seed'], 'opening_index': item['opening_index'],
                      'student_side': side, 'ply_before': p['ply'], 'actor': actor, 'piece_rank': abs(piece),
                      'move': [source_square, dest], 'coordinate_move': [coordinate(source_square), coordinate(dest)]}
            c[actor + '_turns'] += 1
            if victim:
                c[actor + '_captures'] += 1; local[actor + '_captures'] += 1
                if actor == 'teacher':
                    c['student_pieces_lost'] += 1; c['student_major_pieces_lost'] += abs(victim) >= 6
                entry = {**prefix, 'victim_rank': abs(victim), 'victim_in_capturers_trap': dest in TRAPS[p['side']],
                         'trap_overrank_capture': dest in TRAPS[p['side']] and abs(piece) < abs(victim)}
                if actor == 'teacher':
                    previous = record['log']['moves'][index - 1]['move']
                    was_moved = index > 16 and previous[1] == dest and states[index - 1]['board'][previous[0]] == victim
                    recapture = index + 1 < len(record['log']['moves']) and record['log']['moves'][index + 1]['move'][1] == dest
                    entry.update({'student_piece_was_just_moved': was_moved, 'actual_next_turn_recapture': recapture})
                    c['lost_piece_just_moved'] += was_moved; c['actual_immediate_recaptures'] += recapture
                    previous_turn = record['turns'][index - 17] if index > 16 else None
                    if previous_turn and 'search' in previous_turn:
                        parent = states[index - 1]; saved = previous_turn['search']; actual_reply = [source_square, dest]
                        pv = parent
                        for move in saved['pv']:
                            pv = independent_play(pv, move)
                        if abs(saved['value']) < MATE / 2:
                            error = abs(utility(model, pv, side) - saved['value']); max_error = max(max_error, error)
                            if error > 1e-10:
                                raise ValueError('saved ordinary search PV value differs from frozen forward')
                        safe = []
                        for move in independent_moves(parent):
                            if not was_moved or move[0] != previous[0] or list(move) == previous:
                                continue
                            alternative = independent_play(parent, move)
                            if move[1] not in targets(alternative, -side) and not den_entries(alternative, -side):
                                safe.append(list(move))
                        in_pv = len(saved['pv']) >= 2 and saved['pv'][1] == actual_reply
                        victim_in_pv = len(saved['pv']) >= 2 and saved['pv'][1][1] == dest
                        c['student_lost_victim_captured_in_saved_pv'] += victim_in_pv
                        c['student_losses_already_in_saved_pv'] += in_pv
                        c['student_losses_in_pv_with_positive_ordinary_value'] += in_pv and 0 < saved['value'] < MATE / 2
                        c['just_moved_losses_already_in_saved_pv'] += was_moved and in_pv
                        c['just_moved_losses_with_same_piece_safe_alternative'] += bool(safe)
                        entry.update({'student_decision_ply': parent['ply'], 'saved_search_value': saved['value'],
                                      'saved_pv': saved['pv'], 'capture_already_in_saved_pv': in_pv,
                                      'same_victim_capture_in_saved_pv': victim_in_pv,
                                      'same_piece_locally_safe_alternatives': safe,
                                      'actual_reply_student_utility': utility(model, q, side),
                                      'actual_reply_student_wld': list(model.probabilities(Position.from_dict(q))) if independent_outcome(q) is None else None})
                captures.append(entry)
            if abs(piece) == 1 and (source_square in RIVER) != (dest in RIVER):
                c[actor + ('_rat_water_entries' if dest in RIVER else '_rat_water_exits')] += 1
                special.append({**prefix, 'kind': 'rat_enter_water' if dest in RIVER else 'rat_leave_water'})
            if abs(piece) in (6, 7) and abs(source_square % 7 - dest % 7) + abs(source_square // 7 - dest // 7) > 1:
                c[actor + '_river_jumps'] += 1; special.append({**prefix, 'kind': 'lion_tiger_river_jump'})
            if dest in TRAPS[-p['side']]:
                c[actor + '_enemy_trap_entries'] += 1; special.append({**prefix, 'kind': 'enemy_trap_entry'})
            if actor != 'student':
                continue
            before_threats = targets(p, -side); after_threats = targets(q, -side)
            if source_square in before_threats:
                c['student_moved_directly_threatened_piece'] += 1
                escaped = dest not in after_threats
                c['student_threatened_piece_moved_out_of_direct_capture'] += escaped
                if escaped:
                    escapes.append({**prefix, 'before_attackers': before_threats[source_square],
                                    'captured_attacker': bool(victim), 'saved_search_value': turn['search']['value']})
            before_den = den_entries(p, -side)
            if before_den:
                safe = [list(m) for m in independent_moves(p) if not den_entries(independent_play(p, m), -side)]
                chosen_safe = not den_entries(q, -side)
                c['student_turns_facing_direct_den_threat'] += 1
                c['direct_den_threat_with_available_defense'] += bool(safe)
                c['direct_den_threat_available_defense_used'] += bool(safe) and chosen_safe
                den_cases.append({**prefix, 'opponent_direct_den_moves_before': before_den,
                                  'available_one_ply_defenses': safe, 'chosen_removes_direct_den_threat': chosen_safe,
                                  'saved_search_value': turn['search']['value']})
        final = states[-1]; own = [abs(v) for v in final['board'] if v * side > 0]; enemy = [abs(v) for v in final['board'] if v * side < 0]
        repeats = Counter((tuple(p['board']), p['side']) for p in states[16:])
        final_student = [(i, t) for i, t in enumerate(record['turns'], 16) if 'search' in t][-1]
        games.append({**{k:item[k] for k in ['id','condition','seed','opening_index','swap','result']},
                      'final_ply': final['ply'], 'student_pieces_remaining': len(own), 'teacher_pieces_remaining': len(enemy),
                      'student_rank_sum_remaining': sum(own), 'teacher_rank_sum_remaining': sum(enemy),
                      'captures': dict(local), 'repeated_board_side_occurrences': sum(n - 1 for n in repeats.values()),
                      'max_board_side_occurrences': max(repeats.values()),
                      'last_student_decision_ply': states[final_student[0]]['ply'],
                      'last_student_search_value': final_student[1]['search']['value']})
    result = {'schema': 'jungle-dandelion-tactical-events-v1', 'record_date': '2026-12-05',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'post_hoc': True,
              'source_result_sha256': sha256_file(source), 'source_protocol_sha256': sha256_file(protocol),
              'verification_sha256': sha256_file(base/'verification.json'),
              'script_sha256': sha256_file(Path(__file__)), 'completed_games': len(games), 'expected_games': report['expected_games'],
              'excluded_incomplete_games': sum(not r['complete'] for r in report['games']),
              'counts': {k:dict(v) for k,v in counts.items()}, 'games': games, 'capture_events': captures,
              'escape_events': escapes, 'direct_den_threat_cases': den_cases, 'special_rule_events': special,
              'max_saved_ordinary_pv_value_error': max_error, 'seconds': time.perf_counter()-tick,
              'budget_seconds': seconds, 'new_teacher_calls': 0, 'new_searches': 0, 'training_performed': False,
              'limitations': ['local threat/defense does not prove long-term safety', 'same-piece safe alternative is not a full minimax ranking',
                              'legal rules are enforced by the engine; events alone do not prove learned concepts',
                              'rank sums are descriptions, not calibrated animal material values', 'counts exclude the random16-ply opening']}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')
    print(json.dumps({'completed_games':len(games),'counts':result['counts'],'seconds':result['seconds']},ensure_ascii=False))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',default='artifacts/runs/dandelion-matches/v1/tactical-events.json')
    parser.add_argument('--seconds',type=float,default=180)
    args=parser.parse_args(); path=Path(args.output)
    if path.is_absolute() or '..' in path.parts or not 0 < args.seconds <= 180:
        parser.error('project-relative output and at most180seconds required')
    root=args.root.expanduser().resolve();analyze(root,root/path,args.seconds)
