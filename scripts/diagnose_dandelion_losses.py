"""Bounded post-hoc rules-only checks of saved losses; no native/model search."""
import argparse
import json
from pathlib import Path
import sys
import time

_root_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_root_parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
_root_args, _ = _root_parser.parse_known_args()
PROJECT_ROOT = _root_args.root.expanduser().resolve()
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
from jungle_nnue.data.development import sha256_file
from jungle_nnue.engine.decision_verification import TerminalProof
from jungle_nnue.engine.search import MATE
from jungle_nnue.engine.verification import independent_moves, independent_play, replay


def diagnose(root, base, allow_budget_stop=False):
    output = base / 'loss-horizon-diagnostic.json'
    if output.exists():
        raise ValueError('preserve previous diagnostic')
    source = base / 'result.json'; report = json.loads(source.read_text())
    if (base / 'RUNNING').exists():
        raise ValueError('wait for stopped fixed match batch')
    verified = json.loads((base / 'verification.json').read_text())
    if (verified['result_sha256'] != sha256_file(source) or not verified.get('verified_saved_records', verified['complete'])
            or not report['complete'] and not (allow_budget_stop and verified.get('allow_budget_stop'))):
        raise ValueError('require saved-result verification and explicit scope for budget stop')
    start = time.perf_counter(); deadline = start + 120; rows = []; skipped = []
    for item in report['games']:
        if not item['complete']:
            continue
        winner = item['result']['winner']
        if winner == 0 or (item['black'] if winner == 1 else item['white']) != 'Dandelion':
            continue
        path = root / item['path']
        if sha256_file(path) != item['sha256']:
            raise ValueError('saved game changed')
        game = json.loads(path.read_text()); states = replay(game['log'])
        selected = [(i, t) for i, t in enumerate(game['turns'], 16)
                    if 'search' in t and abs(t['search']['value']) < MATE / 2][-3:]
        for index, turn in selected:
            identifier = item['id'] + f'-ply{states[index]["ply"]}'
            if time.perf_counter() >= deadline:
                skipped.append({'case': identifier, 'condition': item['condition'], 'reason': 'batch_deadline'}); continue
            tick = time.perf_counter(); proof = TerminalProof(min(deadline, tick + 5))
            p = states[index]; chosen = turn['search']['move']
            try:
                loses = proof.can_force(independent_play(p, chosen), winner, 3)
                alternatives = []
                if loses:
                    for move in independent_moves(p):
                        if list(move) != chosen and not proof.can_force(independent_play(p, move), winner, 3):
                            alternatives.append(list(move))
                rows.append({'case': identifier, 'game': item['id'], 'condition': item['condition'],
                    'seed': item['seed'], 'opening_index': item['opening_index'],
                    'ply_before': p['ply'], 'student_value': turn['search']['value'], 'chosen': chosen,
                    'chosen_allows_forced_loss_within_four_plies': loses,
                    'alternatives_without_forced_loss_within_four_plies': alternatives,
                    'avoidable_within_horizon': loses and bool(alternatives),
                    'proof_states': proof.states, 'seconds': time.perf_counter()-tick})
            except ValueError as error:
                if str(error) != 'independent verification time budget exceeded':
                    raise
                skipped.append({'case': identifier, 'condition': item['condition'],
                                'reason': 'case_deadline', 'seconds': time.perf_counter()-tick})
    summary = {}
    for condition in sorted({r['condition'] for r in report['games']}):
        cases = [r for r in rows if r['condition'] == condition]
        summary[condition] = {'checked': len(cases),
            'skipped': sum(r['condition'] == condition for r in skipped),
            'chosen_forced_loss': sum(r['chosen_allows_forced_loss_within_four_plies'] for r in cases),
            'avoidable_within_horizon': sum(r['avoidable_within_horizon'] for r in cases),
            'games_with_avoidable_case': len({r['game'] for r in cases if r['avoidable_within_horizon']})}
    result = {'schema': 'jungle-dandelion-loss-horizon-diagnostic-v1', 'record_date': '2026-12-04',
        'post_hoc': True, 'batch_complete': report['complete'],
        'completed_games': sum(r['complete'] for r in report['games']),
        'selection': 'last_three_nonmate_student_turns_in_each_teacher_won_game',
        'result_sha256': sha256_file(source), 'script_sha256': sha256_file(Path(__file__)),
        'horizon': 4, 'batch_limit_seconds': 120, 'case_limit_seconds': 5,
        'rows': rows, 'skipped': skipped, 'summary': summary,
        'elapsed_seconds': time.perf_counter()-start, 'new_teacher_calls': 0, 'training_performed': False,
        'interpretation': 'An alternative escapes only this bounded forced-loss proof, not all future losses.'}
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False); stream.write('\n')
    print(json.dumps({'summary': summary, 'skipped': len(skipped), 'seconds': result['elapsed_seconds']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT, help='project checkout whose frozen rules and artifacts are used')
    parser.add_argument('--run', default='artifacts/runs/dandelion-matches/v1')
    parser.add_argument('--allow-budget-stop', action='store_true')
    args = parser.parse_args(); root = args.root.expanduser().resolve()
    path = Path(args.run)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('project-relative run path required')
    diagnose(root, root / path, args.allow_budget_stop)
