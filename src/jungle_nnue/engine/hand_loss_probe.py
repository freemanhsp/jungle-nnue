"""Bounded, frozen-weight diagnostics of selected handcrafted-opponent losses."""
import json
from pathlib import Path
import time

from ..data.supervision_study import committed_config
from ..restart_matches import _binding, _write
from .decision_verification import TerminalProof
from .evaluation import handcrafted
from .game import position_hash
from .optimized_search import search
from .rules import Position
from .search_experiment import identity, line_audit, load
from .verification import independent_play, replay


def run(root: Path, protocol: Path):
    cfg = committed_config(root, protocol)
    if cfg['schema'] != 'jungle-hand-loss-probe-v1':
        raise ValueError('unsupported diagnostic protocol')
    started = time.perf_counter()
    deadline = started + cfg['total_seconds']
    base = root / cfg['output']
    base.mkdir(parents=True, exist_ok=True)
    target = base / 'result.json'
    if target.exists() or (base / 'progress.json').exists():
        raise ValueError('preserve existing diagnostic output')
    source = json.loads(_binding(root, cfg['source']).read_text())
    scfg = json.loads(_binding(root, cfg['search_protocol']).read_text())
    for path in cfg['unchanged_code']:
        if identity(root, protocol)['code_sha256'][path] != source['code_sha256'][path]:
            raise ValueError('diagnostic changed frozen search/rules/evaluator')
    evaluators, portable = load(root, scfg)
    cases, rows, proofs = [], [], {}
    for selected in cfg['cases']:
        item = next(g for g in source['games'] if g['id'] == selected['game'])
        if not item['complete'] or item['pair'] != ['P-time', 'hand-time']:
            raise ValueError('selected record is not a completed P/hand game')
        pside = 1 if item['black'] == 'P-time' else -1
        if item['result']['winner'] != -pside:
            raise ValueError('selected record is not a P loss')
        game = json.loads(_binding(root, item).read_text())
        states = replay(game['log'])
        p = states[selected['ply']]
        turn = next(t for t in game['turns'] if t['ply_before'] == selected['ply'])
        position = Position.from_dict(p)
        if turn['player'] != 'P-time' or position_hash(position) != turn['position_sha256']:
            raise ValueError('selected state/player binding differs')
        case_id = selected['game'] + '-ply' + str(selected['ply'])
        saved = turn['search']
        saved_error = line_audit(p, saved, portable['P-H128-R10-seed1729'])
        cases.append({'id': case_id, 'source': item, 'position': p,
                      'position_sha256': turn['position_sha256'], 'source_search': saved,
                      'source_pv_score_error': saved_error})
        for setting in cfg['settings']:
            if time.perf_counter() + setting['seconds'] + 3 >= deadline:
                raise TimeoutError('bounded diagnostic deadline exceeded')
            name = setting['model']
            s = search(position, evaluators[name], max_depth=setting['depth'],
                       max_nodes=cfg['max_nodes_per_call'], time_limit=setting['seconds'],
                       stop_on_forced_loss=setting['depth'] == 64).to_dict()
            error = None if s['completed_depth'] == 0 else line_audit(p, s, portable[name])
            proof_values = {}
            for label, move in (('saved_move', saved['move']), ('chosen_move', s['move'])):
                key = (case_id, tuple(move))
                if key not in proofs:
                    proof = TerminalProof(min(deadline, time.perf_counter() + cfg['proof_seconds']))
                    try:
                        forced = proof.can_force(independent_play(p, move), -p['side'], 3)
                    except ValueError as exc:
                        if str(exc) != 'independent verification time budget exceeded':
                            raise
                        forced = None
                    proofs[key] = {'opponent_can_force_win_within_three_more_plies': forced,
                                   'states': proof.states}
                proof_values[label] = proofs[key]
            rows.append({'case': case_id, 'setting': setting, 'search': s,
                         'pv_score_error': error, **proof_values})
            _write(base / 'progress.json', {'complete': False, 'cases': cases, 'rows': rows,
                                           'seconds': time.perf_counter() - started})
        print(json.dumps({'case': case_id, 'rows': len(rows),
                          'seconds': time.perf_counter() - started}), flush=True)
    result = {**identity(root, protocol), 'schema': cfg['schema'], 'record_date': cfg['record_date'],
              'protocol': cfg, 'complete': len(rows) == len(cfg['cases']) * len(cfg['settings']),
              'cases': cases, 'rows': rows, 'seconds': time.perf_counter() - started,
              'teacher_calls': 0, 'training_steps': 0, 'independent_confirmation': False}
    _write(target, result)
    return result
