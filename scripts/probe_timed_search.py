"""Probe existing alpha-beta on frozen reviewed games; no teacher or training."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.supervision_study import committed_config
from jungle_nnue.dandelion_matches import models
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.decision_verification import TerminalProof
from jungle_nnue.engine.rules import Position
from jungle_nnue.engine.search import MATE, search
from jungle_nnue.engine.verification import digest, independent_moves, independent_outcome, independent_play, replay


def bound(root, item):
    p = Path(item['path'])
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('project-relative input required')
    path = root / p
    if sha256_file(path) != item['sha256']:
        raise ValueError('changed input: ' + str(p))
    return path


def audit_line(p, result, portable):
    if result['completed_depth'] == 0:
        if result['value'] is not None:
            raise ValueError('unfinished first iteration must have no score')
        return None
    if not result['pv'] or result['move'] != result['pv'][0]:
        raise ValueError('missing chosen principal variation')
    leaf = p
    for move in result['pv']:
        leaf = independent_play(leaf, move)
    outcome = independent_outcome(leaf)
    n = len(result['pv'])
    if outcome is not None:
        value = 0. if not outcome['winner'] else (MATE - n) * outcome['winner'] * leaf['side']
    else:
        if n != result['completed_depth']:
            raise ValueError('nonterminal PV must reach completed depth')
        w, l, _ = portable.predict(observation(Position.from_dict(leaf), check_terminal=False))
        value = w - l
    error = abs(result['value'] - (-1)**n * value)
    if error > 1e-6:
        raise ValueError('independent PV leaf score mismatch')
    return error


def run(root, protocol):
    cfg = committed_config(root, protocol)
    if (cfg['schema'] != 'jungle-timed-search-probe-v1'
            or cfg['time_limits'] != [0.1, 0.5, 1.0, 3.0]
            or cfg['max_depth'] != 64 or cfg['max_nodes'] != 2000000
            or cfg['seconds'] != 180 or len(cfg['cases']) != 9):
        raise ValueError('unexpected bounded probe protocol')
    output = root / cfg['output']
    if output.exists():
        raise ValueError('preserve previous probe output')
    started = time.perf_counter(); deadline = started + cfg['seconds']
    mc = json.loads(bound(root, cfg['match_protocol']).read_text())
    report_path = bound(root, cfg['match_result'])
    report = json.loads(report_path.read_text())
    receipt = json.loads(bound(root, cfg['match_verification']).read_text())
    if not receipt['verified_saved_records'] or receipt['result_sha256'] != sha256_file(report_path):
        raise ValueError('require verified match records')
    evaluators, portable = models(root, mc)
    records = {r['id']: r for r in report['games'] if r['complete']}
    saved = {}; rows = []; cases = []
    for case in cfg['cases']:
        game_id = case['game']
        if game_id not in saved:
            item = records[game_id]
            game = json.loads(bound(root, item).read_text())
            saved[game_id] = (game, replay(game['log']))
        game, states = saved[game_id]
        p = next(s for s in states if s['ply'] == case['ply_before'])
        player = case['player']; evaluator = evaluators[player]
        position = Position.from_dict(p)
        if independent_outcome(p) is not None:
            raise ValueError('probe requires nonterminal parent')
        fast = evaluator.probabilities(position)
        reference = portable[player].predict(observation(position, check_terminal=False))
        if max(abs(a-b) for a,b in zip(fast, reference)) > 1e-6:
            raise ValueError('parent fast/portable mismatch')
        cases.append({**case, 'position': p, 'position_sha256': digest(p),
                      'game_binding': records[game_id], 'root_wld': fast})
        baseline = next((t['search'] for t in game['turns']
                         if t.get('ply_before') == p['ply'] and t.get('evaluator') == player), None)
        for label, depth, limit in [('depth2', 2, 5.), ('depth4', 4, 5.),
                                  *[(f'time{t:g}', 64, t) for t in cfg['time_limits']]]:
            remaining = deadline - time.perf_counter()
            if remaining < limit + 3:
                raise TimeoutError('bounded probe deadline exceeded')
            result = search(position, evaluator, max_depth=depth, max_nodes=cfg['max_nodes'], time_limit=limit).to_dict()
            if result['move'] not in [list(m) for m in independent_moves(p)]:
                raise ValueError('illegal chosen move')
            if label == 'depth2' and baseline is not None and any(
                    result[k] != baseline[k] for k in ('move', 'value', 'completed_depth', 'pv')):
                raise ValueError('depth2 differs from saved match baseline')
            error = audit_line(p, result, portable[player])
            proof = TerminalProof(min(deadline, time.perf_counter() + 2))
            try:
                forced = proof.can_force(independent_play(p, result['move']), -p['side'], 3)
                proof_status = 'checked'
            except ValueError as exc:
                if str(exc) != 'independent verification time budget exceeded':
                    raise
                forced = None; proof_status = 'timeout'
            row = {'case': case['id'], 'kind': case['kind'], 'player': player,
                   'setting': label, 'limits': {'max_depth': depth, 'max_nodes': cfg['max_nodes'], 'time_limit': limit},
                   'search': result, 'pv_score_error': error,
                   'chosen_allows_forced_loss_within_four_plies': forced, 'proof_status': proof_status,
                   'proof_states': proof.states}
            rows.append(row)
        print(json.dumps({'case': case['id'], 'rows': len(rows), 'seconds': time.perf_counter()-started}), flush=True)
    result = {'schema': 'jungle-timed-search-probe-result-v1', 'record_date': cfg['record_date'],
              'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
              'git_dirty': False, 'protocol_path': protocol.relative_to(root).as_posix(),
              'protocol_sha256': sha256_file(protocol), 'protocol': cfg,
              'code_sha256': {p.relative_to(root).as_posix(): sha256_file(p)
                              for p in sorted((root/'src/jungle_nnue').rglob('*.py'))},
              'script_sha256': sha256_file(Path(__file__)),
              'python': platform.python_version(), 'platform': platform.platform(),
              'cases': cases, 'rows': rows, 'complete': len(rows) == 54,
              'seconds': time.perf_counter()-started, 'teacher_calls': 0, 'training_steps': 0, 'new_games': 0,
              'scope': 'Posthoc development diagnostics; one timing sample per cell, no strength claim.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False); stream.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/timed-search-probe-v1.json')
    args = parser.parse_args()
    run(ROOT, ROOT / args.config)
