"""Common-depth comparisons of frozen short/long scale-study models."""
import json
import os
import copy
from pathlib import Path
import time

from .capacity_restart_matches import WideF1Evaluator
from .data.development import sha256_file
from .data.supervision_study import committed_config, provenance
from .engine.context import observation
from .engine.evaluation import handcrafted
from .engine.game import Game
from .inference import CPUModel
from .leaf_transfer_matches import FastEvaluator, play_game, audit_game, game_metrics
from .pikafish_transfer.inference import TransferCPU
from .restart_matches import _binding, _write, make_openings, inventory, summarize


class PortableEvaluator:
    """Adapt an independent probability model to the scalar search-audit API."""

    def __init__(self, model):
        self.model = model

    def predict(self, record):
        return self.model.predict(record)

    def __call__(self, position):
        win, loss, _ = self.predict(observation(position, check_terminal=False))
        return win - loss


def selected_players(result):
    players = {}
    for trial in result['trials']:
        if trial['seed'] == 1729:
            for selection in trial['selections'].values():
                players[selection['condition']] = {k: selection[k] for k in ('path', 'sha256', 'binding')}
                players[selection['condition']]['spec'] = trial['spec']
                players[selection['condition']]['state_sha256'] = selection['selected_sha256']
    for trial in result['historical']:
        if trial['seed'] == 1729:
            players[trial['condition']] = {k: trial[k] for k in ('path', 'sha256', 'binding', 'spec')}
            players[trial['condition']]['state_sha256'] = trial['selected_sha256']
    return players


def comparison_key(cfg, assignment):
    def model_key(name):
        if name == 'handcrafted':
            return ('handcrafted',)
        item = cfg['players'][name]
        return (json.dumps(item['spec'], sort_keys=True), item['state_sha256'])
    return (assignment['opening_index'], model_key(assignment['black']), model_key(assignment['white']))


def planned_pairs(architectures):
    pairs = []
    for architecture in architectures:
        pairs.extend([[architecture + '-C100-S', architecture + '-C10-S'],
                      [architecture + '-C100-S', architecture + '-R10'],
                      [architecture + '-C100-L', architecture + '-C10-L'],
                      [architecture + '-C100-L', 'handcrafted'],
                      [architecture + '-R10', 'handcrafted']])
    return pairs


def run(root, protocol):
    root = Path(root); protocol = root / protocol
    cfg = committed_config(root, protocol)
    if (cfg['schema'] != 'jungle-large-data-matches-v1' or cfg['model_seed'] != 1729
            or cfg['opening_count'] != 8 or cfg['opening_plies'] != 16
            or cfg['search'] != {'max_depth': 2, 'max_nodes': 250000, 'time_limit': 10}
            or cfg['limits'] != {'seconds': 3600, 'nodes': 40000000, 'artifact_bytes': 600000000}):
        raise ValueError('frozen scale match contract differs')
    result = json.loads(_binding(root, cfg['training_result']).read_text())
    verification = json.loads(_binding(root, cfg['training_verification']).read_text())
    if (not verification['passed'] or verification['training_result_sha256'] != cfg['training_result']['sha256']
            or result['schema'] != 'jungle-large-data-training-result-v1'
            or cfg['players'] != selected_players(result)
            or cfg['pairs'] != planned_pairs(cfg['architectures'])):
        raise ValueError('all selected models must be frozen and independently verified')
    forbidden = json.loads(_binding(root, cfg['forbidden']).read_text())
    if forbidden.get('schema') != 'jungle-large-data-opening-exclusion-v1':
        raise ValueError('opening exclusion metadata differs')
    base = root / cfg['output']; base.mkdir(parents=True, exist_ok=True)
    lock = base / 'RUNNING'; fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600); os.close(fd)
    try:
        return _run(root, protocol, cfg, base, forbidden)
    finally:
        lock.unlink()


def _run(root, protocol, cfg, base, forbidden):
    started = time.perf_counter()
    ident = provenance(root, protocol)
    ident['code_sha256'] = {p.relative_to(root).as_posix(): sha256_file(p) for p in (root / 'src/jungle_nnue').rglob('*.py')}
    if (base / 'result.json').exists():
        raise ValueError('preserve completed or interrupted batch result')
    progress_path = base / 'progress.json'
    previous = json.loads(progress_path.read_text()) if progress_path.exists() else None
    if previous is not None and previous['identity'] != ident:
        raise ValueError('resume code/protocol changed')
    elapsed_before = previous['elapsed_seconds'] if previous else 0.
    deadline = started + cfg['limits']['seconds'] - elapsed_before
    models = {'handcrafted': handcrafted}; portable = {'handcrafted': handcrafted}
    for name, item in cfg['players'].items():
        document = json.loads(_binding(root, item).read_text())
        if item['spec']['kind'] == 'f1':
            models[name] = WideF1Evaluator(document, item['spec'], item['binding'])
            portable[name] = PortableEvaluator(CPUModel(document))
        else:
            models[name] = FastEvaluator(document, item['spec'], item['binding'])
            portable[name] = PortableEvaluator(TransferCPU(document))
    openings = make_openings(cfg, set(forbidden['families']))
    _write(base / 'openings.json', openings)
    forward = []
    for index, opening in enumerate(openings['games']):
        for offset, position in enumerate(Game.replay(opening['log']).positions[-2:]):
            obs = observation(position, check_terminal=False)
            for name in cfg['players']:
                actual = models[name].predict(obs); expected = portable[name].predict(obs)
                error = max(abs(a - b) for a, b in zip(actual, expected))
                if error > 1e-10:
                    raise ValueError('fast/portable opening forward differs')
                forward.append({'opening': index, 'offset': offset, 'player': name, 'error': error})
    _write(base / 'forward.json', forward)
    folder = base / 'games'; folder.mkdir(exist_ok=True)
    assignments = inventory(cfg); games = []; used = 0; stop = None; cache = {}
    # Resume only completed, already-audited games; interrupted batches are explicit.
    for assignment in assignments:
        key = comparison_key(cfg, assignment)
        if key in cache:
            source = cache[key]
            games.append({**copy.deepcopy(source), **assignment,
                'reused_from': source['id'], 'source_assignment': {k: source[k] for k in assignment}})
            _write(progress_path, {'identity': ident, 'games': games,
                'elapsed_seconds': elapsed_before + time.perf_counter() - started, 'charged_nodes': used})
            print('reuse identical states', assignment['id'], 'from', source['id'], flush=True)
            continue
        path = folder / (assignment['id'] + '.json'); receipt = folder / (assignment['id'] + '-audit.json')
        opening = openings['games'][assignment['opening_index']]['log']
        if path.exists():
            saved = json.loads(path.read_text())
            if not saved['complete'] or not receipt.exists():
                raise ValueError('inspect incomplete or unaudited saved game before resuming')
            record = json.loads(receipt.read_text())
            if record['game_sha256'] != sha256_file(path) or record['identity'] != ident:
                raise ValueError('saved game/identity changed')
            metrics = game_metrics(saved); used += metrics['nodes']
        else:
            if time.perf_counter() + 60 >= deadline or used >= cfg['limits']['nodes'] or (base / 'STOP').exists():
                stop = 'batch_budget_or_stop'; break
            def checkpoint(part):
                _write(path, part)
            saved, nodes = play_game(opening, assignment, models, cfg['search'], deadline - 60,
                                     cfg['limits']['nodes'] - used, checkpoint)
            used += nodes; _write(path, saved)
            verified = audit_game(saved, opening, assignment, cfg['search'], portable, deadline)
            _write(receipt, {'identity': ident, 'game_sha256': sha256_file(path), 'verification': verified})
            metrics = game_metrics(saved)
        games.append({**assignment, **metrics, 'path': path.relative_to(root).as_posix(), 'sha256': sha256_file(path)})
        if saved['complete']:
            cache[key] = games[-1]
        _write(progress_path, {'identity': ident, 'games': games,
            'elapsed_seconds': elapsed_before + time.perf_counter() - started, 'charged_nodes': used})
        print('game', assignment['id'], metrics['result'], flush=True)
        if not saved['complete']:
            stop = saved['stop_reason']; break
        if sum(p.stat().st_size for p in base.rglob('*') if p.is_file()) > cfg['limits']['artifact_bytes']:
            raise ValueError('match storage budget exceeded')
    report = {'schema': 'jungle-large-data-match-result-v1', **ident, 'games': games,
        'expected_games': len(assignments), 'complete': len(games) == len(assignments) and all(g['complete'] for g in games),
        'summary': summarize(games, cfg['pairs']), 'charged_nodes': used, 'stop_reason': stop,
        'physical_games': sum('reused_from' not in g for g in games),
        'reused_comparisons': sum('reused_from' in g for g in games),
        'elapsed_seconds': elapsed_before + time.perf_counter() - started, 'forward_checks': len(forward),
        'maximum_forward_difference': max(x['error'] for x in forward),
        'opening_sha256': sha256_file(base / 'openings.json'), 'forbidden': cfg['forbidden'],
        'training_performed': False, 'confirmation_opened': False, 'teacher_calls': 0}
    _write(base / 'result.json', report)
    return report
