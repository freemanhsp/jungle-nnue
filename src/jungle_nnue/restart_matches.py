"""Frozen F1 restart-data matches; resumable games and independent replay audits."""
from collections import Counter
import json
import os
from pathlib import Path
import random
import time

from .data.development import sha256_file
from .data.katago_v201 import board_family
from .data.supervision_study import committed_config
from .engine.context import observation
from .engine.evaluation import handcrafted
from .engine.game import Game, position_hash
from .engine.rules import initial_position, legal_moves, adjudicate
from .engine.verification import replay, independent_moves, independent_play
from .inference import CPUModel
from .leaf_transfer_matches import FastEvaluator, play_game, audit_game, game_metrics

NAMES = ('N', 'R2', 'R10')
PAIRS = [['N', 'handcrafted'], ['R2', 'handcrafted'], ['R10', 'handcrafted'],
         ['R2', 'N'], ['R10', 'N']]


def _path(root, value):
    p = Path(value)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('project-relative paths required')
    return root / p


def _write(path, value):
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def _binding(root, item):
    p = _path(root, item['path'])
    if sha256_file(p) != item['sha256']:
        raise ValueError('bound file changed: ' + item['path'])
    return p


def _family(position):
    return board_family(observation(position, check_terminal=False)['board'], 0, 'draw', 'none')


def _models(root, cfg):
    result = json.loads(_binding(root, cfg['training_result']).read_text())
    trials = result['trials']
    expected = {(n, s) for n in NAMES for s in (1729, 1730, 1731)}
    if len(trials) != 9 or {(r['condition'], r['seed']) for r in trials} != expected:
        raise ValueError('all nine frozen trials are required')
    models = {'handcrafted': handcrafted}; portable = {}
    for r in trials:
        if (r['spec'] != {'kind': 'f1'} or r['selected_step'] < 0
                or r['protocol_sha256'] != cfg['training_protocol']['sha256']):
            raise ValueError('frozen F1 model identity differs')
        document = json.loads(_binding(root, r).read_text())
        _binding(root, {'path': r['checkpoint_path'], 'sha256': r['checkpoint_sha256']})
        provenance = {k: r[k] for k in ('protocol_sha256', 'condition', 'seed')}
        provenance['step'] = r['selected_step']
        checked = FastEvaluator(document, r['spec'], provenance)
        if r['seed'] == cfg['model_seed']:
            models[r['condition']] = checked; portable[r['condition']] = CPUModel(document)
    return result, models, portable


def make_openings(cfg, forbidden=()):
    """Only board metadata controls rejection; public first eight plies are exempt."""
    chosen = []; rejected = []; seen = set(); seed = cfg['opening_seed']
    for _ in range(10000):
        game = Game(initial_position()); rng = random.Random(seed); oracle_rng = random.Random(seed)
        for _ in range(cfg['opening_plies']):
            if adjudicate(game.position) is not None:
                break
            move = rng.choice(sorted(legal_moves(game.position)))
            independent = oracle_rng.choice(sorted(independent_moves(game.position.to_dict())))
            if move.to_list() != list(independent):
                raise ValueError('opening legal move order differs')
            old = game.position.to_dict(); game.push(move)
            if independent_play(old, independent) != game.position.to_dict():
                raise ValueError('independent opening transition differs')
        families = {_family(p) for p in game.positions[9:]}
        valid = (len(game.moves) == cfg['opening_plies'] and adjudicate(game.position) is None
                 and not families.intersection(forbidden) and not families.intersection(seen))
        if valid:
            replay(game.to_dict()); chosen.append({'seed': seed, 'log': game.to_dict()}); seen.update(families)
        else:
            rejected.append(seed)
        seed += 1
        if len(chosen) == cfg['opening_count']:
            return {'games': chosen, 'rejected_seeds': rejected, 'public_prefix_plies': 8}
    raise ValueError('predeclared opening metadata search limit exhausted')


def inventory(cfg):
    return [{'id': f'pair{pi}-opening{oi}-swap{swap}', 'pair': pair, 'opening_index': oi,
             'swap': swap, 'black': pair[swap], 'white': pair[1-swap]}
            for pi, pair in enumerate(cfg['pairs']) for oi in range(cfg['opening_count']) for swap in (0, 1)]


def summarize(games, pairs):
    result = {}
    for first, second in pairs:
        rows = [r for r in games if r['pair'] == [first, second] and r['complete']]
        scores = [.5 if not r['result']['winner'] else
                  float((r['black'] if r['result']['winner'] == 1 else r['white']) == first) for r in rows]
        result[first + ' / ' + second] = {'games': len(rows), 'wins': scores.count(1.),
            'draws': scores.count(.5), 'losses': scores.count(0.),
            'score_fraction': sum(scores)/len(scores) if scores else None,
            'mean_played_plies': sum(r['turns'] for r in rows)/len(rows) if rows else None,
            'terminal_reasons': dict(Counter(r['result']['reason'] for r in rows))}
    return result


def _merge(record, previous, opening):
    if previous:
        record['turns'] = previous['turns'] + record['turns']
    record['opening_plies'] = len(opening['moves'])
    record['opening_sha256'] = position_hash(Game.replay(opening).position)
    return record


def run(root, protocol):
    root = Path(root); protocol = Path(protocol)
    if not protocol.is_absolute():
        protocol = root / protocol
    cfg = committed_config(root, protocol)
    training = json.loads(_binding(root, cfg['training_protocol']).read_text())
    m = training['matches']
    cfg = {**cfg, 'opening_seed': m['seed'], 'opening_count': m['count'], 'opening_plies': m['plies'],
           'model_seed': m['model_seed'], 'pairs': m['pairs'],
           'search': {k: m[k] for k in ('max_depth', 'max_nodes', 'time_limit')},
           'limits': {k: m[k] for k in ('seconds', 'nodes', 'artifact_bytes')},
           'isolation_inputs': [training['inputs'][k] for k in ('natural', 'r10000', 'dev')]}
    if (cfg['pairs'] != PAIRS or cfg['opening_seed'] != 73140500
            or cfg['opening_count'] != 8 or cfg['opening_plies'] != 16
            or cfg['model_seed'] != 1729 or cfg['search']['max_depth'] != 2
            or cfg['search']['max_nodes'] != 250000 or cfg['search']['time_limit'] != 10
            or not 0 < cfg['limits']['seconds'] <= 2400 or not 0 < cfg['limits']['nodes'] <= 20000000
            or not 0 < cfg['limits']['artifact_bytes'] <= 300000000):
        raise ValueError('frozen match inventory or limits differ')
    _, models, portable = _models(root, cfg)
    base = _path(root, cfg['output']); base.mkdir(parents=True, exist_ok=True)
    lock = base / 'RUNNING'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        return _run_locked(root, protocol, cfg, base, models, portable)
    finally:
        lock.unlink()


def _run_locked(root, protocol, cfg, base, models, portable):
    source = [Path(__file__), Path(__file__).with_name('leaf_transfer_matches.py'),
              *sorted((root / 'src/jungle_nnue/engine').glob('*.py')),
              *[root / 'src/jungle_nnue' / p for p in ('features.py', 'inference.py', 'captures.py')]]
    identity = {'protocol_sha256': sha256_file(protocol), 'training_result': cfg['training_result'],
                'code_sha256': {p.relative_to(root).as_posix(): sha256_file(p) for p in source}}
    state_path = base / 'progress.json'; started = time.perf_counter()
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        **identity, 'elapsed_seconds': 0., 'lost_node_reserve': 0, 'active': False}
    if any(state[k] != v for k, v in identity.items()):
        raise ValueError('resume inputs/code changed')
    if state['active']:
        # The underlying driver checkpoints each 25 moves; charge all unseen work conservatively.
        state['elapsed_seconds'] += max(0., time.time() - state['updated_wall'])
        state['lost_node_reserve'] += 25 * cfg['search']['max_nodes']
    elapsed_before = state['elapsed_seconds']; deadline = started + cfg['limits']['seconds'] - elapsed_before
    forbidden = set()
    for item in cfg.get('isolation_inputs', []):
        with _binding(root, item).open() as stream:
            for line in stream:
                row = json.loads(line)
                forbidden.add(board_family(row['board'], 0, 'draw', 'none'))
    opening_document = make_openings(cfg, forbidden); opening_path = base / 'openings.json'
    if opening_path.exists() and json.loads(opening_path.read_text()) != opening_document:
        raise ValueError('opening identities or metadata isolation changed')
    _write(opening_path, opening_document)
    openings = [r['log'] for r in opening_document['games']]
    forward_error = 0.
    for opening in openings:
        record = observation(Game.replay(opening).position, check_terminal=False)
        for name in NAMES:
            forward_error = max(forward_error, max(abs(a-b) for a,b in
                zip(models[name].predict(record), portable[name].predict(record))))
    if forward_error > 1e-10:
        raise ValueError('fast/portable forward differs')
    folder = base / 'games'; folder.mkdir(exist_ok=True); games = []; used = state['lost_node_reserve']
    def progress(active):
        state.update(elapsed_seconds=elapsed_before + time.perf_counter()-started,
                     updated_wall=time.time(), active=active, charged_nodes=used)
        _write(state_path, state)
        if sum(p.stat().st_size for p in base.rglob('*') if p.is_file()) > cfg['limits']['artifact_bytes']:
            raise ValueError('match artifact budget exceeded')
    progress(False)
    for assignment in inventory(cfg):
        path = folder / (assignment['id'] + '.json'); receipt = folder / (assignment['id'] + '-audit.json')
        opening = openings[assignment['opening_index']]
        previous = json.loads(path.read_text()) if path.exists() else None
        prior_nodes = game_metrics(previous)['nodes'] if previous else 0
        used += prior_nodes
        if previous and receipt.exists():
            audit = json.loads(receipt.read_text())
            if audit['game_sha256'] != sha256_file(path) or audit['identity'] != identity:
                raise ValueError('saved audited game changed')
        elif previous:
            verified = audit_game(previous, opening, assignment, cfg['search'], models, deadline)
            _write(receipt, {'identity': identity, 'game_sha256': sha256_file(path), 'verification': verified})
        if not previous or not previous['complete']:
            if time.perf_counter() + 60 >= deadline or used >= cfg['limits']['nodes']:
                break
            if previous and previous['stop_reason'] == 'incomplete_depth':
                raise ValueError('inspect failed common-depth search before resuming')
            progress(True)
            def checkpoint(part):
                _write(path, _merge(part, previous, opening)); progress(True)
            current, _ = play_game(previous['log'] if previous else opening, assignment, models,
                cfg['search'], deadline-60, cfg['limits']['nodes']-used, checkpoint)
            current = _merge(current, previous, opening); _write(path, current)
            used += game_metrics(current)['nodes'] - prior_nodes
            progress(False)
            verified = audit_game(current, opening, assignment, cfg['search'], models, deadline)
            _write(receipt, {'identity': identity, 'game_sha256': sha256_file(path), 'verification': verified})
        else:
            current = previous
        games.append({**assignment, **game_metrics(current), 'path': path.relative_to(root).as_posix(),
                      'sha256': sha256_file(path)})
        progress(False)
        print('match', assignment['id'], current['log']['result'], flush=True)
        if not current['complete']:
            break
    _models(root, cfg); progress(False)
    result = {**identity, 'schema': 'jungle-restart-matches-v1', 'games': games,
        'complete': len(games) == 80 and all(g['complete'] for g in games), 'expected_games': 80,
        'summary': summarize(games, cfg['pairs']), 'charged_nodes': used,
        'elapsed_seconds': state['elapsed_seconds'], 'maximum_forward_difference': forward_error,
        'opening_sha256': sha256_file(opening_path), 'isolation_families': len(forbidden),
        'training_performed': False, 'confirmation_opened': False}
    _write(base / 'result.json', result)
    return result
