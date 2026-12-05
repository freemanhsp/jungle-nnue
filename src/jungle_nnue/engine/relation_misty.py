"""Frozen v3 relation models, metadata exclusions and descriptive Misty results."""
import csv
import json
from pathlib import Path
import statistics
import time

from ..data.development import sha256_file
from ..restart_matches import _binding, _family, _write
from .game import Game

SCHEMA = 'jungle-misty-relations-v1'
MODES = {'none': 'P', 'full': 'PT-full', 'terrain': 'PT-terrain'}
LIMITS = {'max_depth': 64, 'max_nodes': 2000000, 'time_limit': .1}
TIERS = {'Misty-D1': {'depth': 1, 'movetime': 0, 'nodes': 200000},
         'Misty-D2': {'depth': 2, 'movetime': 0, 'nodes': 200000},
         'Misty-D4': {'depth': 4, 'movetime': 0, 'nodes': 200000},
         'Misty-T100': {'depth': 24, 'movetime': 100, 'nodes': 200000}}


def relation_players(result):
    expected = {(m, c, s) for m in ('none', 'full', 'dedup', 'relative', 'terrain')
                for c in ('N', 'C10', 'C100') for s in (1729, 1730, 1731)}
    trials = result['trials']
    if (len(trials) != 45 or {(t['mode'], t['data_condition'], t['seed']) for t in trials} != expected):
        raise ValueError('require all 45 frozen relation trajectories')
    players = {}
    for trial in trials:
        mode = trial['mode']
        if mode not in MODES or trial['seed'] != 1729 or trial['data_condition'] != 'C100':
            continue
        spec = {'hidden': 128, 'mode': mode, 'mirror': True}
        binding = trial['binding']
        if (trial['spec'] != spec or binding['mode'] != mode or binding['seed'] != 1729
                or binding['condition'] != 'C100' or binding['step'] != trial['selected_step']):
            raise ValueError('relation selected model identity differs')
        players[MODES[mode] + '-C100-seed1729'] = {
            **{k: trial[k] for k in ('path', 'sha256', 'binding')},
            'spec': {'kind': 'relation-v3', **spec},
            'state_sha256': trial['selected_sha256']}
    return players


def load_relation_models(root, cfg):
    from ..pikafish_transfer.relation_evaluator import RelationFastEvaluator
    from ..pikafish_transfer.relation_model import RelationCPU
    result = json.loads(_binding(root, cfg['training_result']).read_text())
    checked = json.loads(_binding(root, cfg['training_verification']).read_text())
    if (result['schema'] != 'jungle-relation-training-result-v1' or not checked['passed']
            or checked['trajectories'] != 45
            or checked['training_result_sha256'] != cfg['training_result']['sha256']
            or cfg['players'] != relation_players(result)):
        raise ValueError('require matching verified frozen relation selections')
    evaluators = {}; portable = {}
    for name, item in cfg['players'].items():
        document = json.loads(_binding(root, item).read_text())
        evaluators[name] = RelationFastEvaluator(document, item['spec'], item['binding'])
        portable[name] = RelationCPU(document)
    return evaluators, portable


def validate_protocol(cfg):
    names = {name + '-C100-seed1729' for name in MODES.values()}
    if (cfg['schema'] != SCHEMA or set(cfg['students']) != names
            or cfg['opening_count'] != 2 or cfg['opening_plies'] != 16
            or any(v != {'model': k, 'search': 'optimized', 'limits': LIMITS}
                   for k, v in cfg['students'].items())
            or cfg['tiers'] != TIERS or cfg['referee'] != 'jungle-scoring0-draw-none-v1:400/200/NONE'
            or cfg['den_extension'] is not False or cfg['noise'] != 0 or cfg['seed'] != 1729
            or not 0 < cfg['match_seconds'] <= 900 or not 0 < cfg['max_nodes'] <= 200000000
            or not 0 < cfg['artifact_bytes'] <= 100000000
            or not 0 < cfg['probe_seconds'] <= 90 or not 0 < cfg['verification_seconds'] <= 300):
        raise ValueError('unexpected 48-game relation comparison inventory or budget')


def prepare_exclusions(root, cfg):
    """Read verified historical games, never labels or model probabilities."""
    started = time.perf_counter()
    if cfg['schema'] != 'jungle-misty-relations-exclusions-v1':
        raise ValueError('unexpected relation opening preparation')
    root = Path(root); target = root / cfg['output']
    if target.exists():
        raise ValueError('preserve previous relation opening exclusions')
    previous = json.loads(_binding(root, cfg['base']).read_text())
    if (previous['schema'] != 'jungle-misty-scale-opening-exclusion-v1'
            or previous['public_prefix_plies'] != 8 or previous['confirmation_opened']):
        raise ValueError('base opening metadata contract differs')
    families = set(previous['families']); inputs = []; games = states = 0
    for source in cfg['sources']:
        result = json.loads(_binding(root, source['result']).read_text())
        if source['kind'] == 'native_misty':
            checked = json.loads(_binding(root, source['verification']).read_text())
            if (not checked['verified_saved_records'] or not result['complete']
                    or checked['result_sha256'] != source['result']['sha256']):
                raise ValueError('historical Misty matches must be verified')
        elif source['kind'] == 'relations':
            if (result['schema'] != 'jungle-relation-matches-v1'
                    or result['complete_games'] != 48 or len(result['audits']) != 48
                    or any(a['maximum_score_error'] > 1e-5 for a in result['audits'])):
                raise ValueError('historical relation match audit differs')
        else:
            raise ValueError('unknown opening source kind')
        for item in result['games']:
            if not item['complete']:
                raise ValueError('only completed historical games are expected')
            bound = item if 'path' in item else {
                'path': str(Path(source['result']['path']).parent / (item['id'] + '.json')),
                'sha256': item['sha256']}
            path = _binding(root, bound)
            positions = Game.replay(json.loads(path.read_text())['log']).positions[9:]
            families.update(_family(p) for p in positions)
            inputs.append({'path': path.relative_to(root).as_posix(), 'sha256': bound['sha256']})
            games += 1; states += len(positions)
    target.parent.mkdir(parents=True, exist_ok=True)
    report = {'schema': 'jungle-misty-scale-opening-exclusion-v1',
              'record_date': cfg['record_date'], 'base': cfg['base'], 'sources': cfg['sources'],
              'base_family_count': len(previous['families']), 'families': sorted(families),
              'source_inputs': inputs, 'additional_games_read': games,
              'additional_nonpublic_states_read': states, 'public_prefix_plies': 8,
              'teacher_calls': 0, 'confirmation_opened': False, 'label_files_read': 0,
              'seconds': time.perf_counter() - started,
              'preparer_sha256': sha256_file(Path(__file__))}
    _write(target, report)
    return report


def analyze(root, protocol):
    root = Path(root); cfg = json.loads(Path(protocol).read_text()); validate_protocol(cfg)
    base = root / cfg['output']; target = base / 'analysis.json'
    if target.exists():
        raise ValueError('preserve previous relation Misty analysis')
    result_path = base / 'matches.json'; check_path = base / 'verification.json'
    result = json.loads(result_path.read_text()); checked = json.loads(check_path.read_text())
    if (not checked['verified_saved_records'] or checked['result_sha256'] != sha256_file(result_path)
            or cfg != result['protocol'] or result['protocol_sha256'] != sha256_file(protocol)):
        raise ValueError('require matching verified relation Misty matches')
    from .misty_match_experiment import load_openings
    openings = json.loads((base / 'openings.json').read_text())
    if load_openings(root, cfg) != openings:
        raise ValueError('saved new opening recipe differs')
    def score(game):
        if not game['complete']:
            return None
        winner = game['result']['winner']
        return .5 if not winner else float(
            (game['black'] if winner == 1 else game['white']) == game['student'])
    def summarize(games):
        scores = [score(g) for g in games if g['complete']]
        return {'games': len(scores), 'wins': scores.count(1.), 'draws': scores.count(.5),
                'losses': scores.count(0.),
                'score_fraction': statistics.mean(scores) if scores else None}
    groups = {name: {'overall': summarize([g for g in result['games'] if g['student'] == name]),
                    'tiers': {tier: summarize([g for g in result['games']
                                              if g['student'] == name and g['tier'] == tier])
                              for tier in cfg['tiers']}} for name in cfg['students']}
    for name, group in groups.items():
        for tier, cell in group['tiers'].items():
            expected = result['summary'][name + ' / ' + tier]
            if any(cell[k] != expected[k] for k in cell):
                raise ValueError('independent score aggregation differs')
    index = {(g['student'], g['tier'], g['opening_index'], g['swap']): g
             for g in result['games'] if g['complete']}
    paired = {}
    names = [name + '-C100-seed1729' for name in MODES.values()]
    for first, second in [(names[1], names[0]), (names[2], names[0]), (names[2], names[1])]:
        comparisons = []
        for tier in cfg['tiers']:
            for opening in range(2):
                for swap in range(2):
                    a = index.get((first, tier, opening, swap)); b = index.get((second, tier, opening, swap))
                    if a and b:
                        comparisons.append({'tier': tier, 'opening': opening, 'swap': swap,
                                            'first_game': a['id'], 'second_game': b['id'],
                                            'score_delta': score(a) - score(b)})
        delta = [r['score_delta'] for r in comparisons]
        paired[first + ' minus ' + second] = {
            'comparisons': len(delta), 'improved': sum(d > 0 for d in delta),
            'same': delta.count(0.), 'worse': sum(d < 0 for d in delta),
            'mean_score_delta': statistics.mean(delta) if delta else None, 'rows': comparisons}
    games = []
    for item in result['games']:
        record = json.loads(_binding(root, item).read_text()); takes = lost = 0
        positions = {p.ply: p for p in Game.replay(record['log']).positions}
        for turn in record['turns']:
            position = positions[turn['ply_before']]
            if position.board[turn['search']['move'][1]]:
                if turn['player'] == item['student']: takes += 1
                else: lost += 1
        games.append({**{k: item[k] for k in ('id', 'student', 'tier', 'opening_index', 'swap',
                                             'turns', 'complete', 'path', 'sha256')},
                      'score': score(item), 'reason': item['result']['reason'] if item['complete'] else None,
                      'student_takes': takes, 'student_lost': lost})
    training = json.loads(_binding(root, cfg['training_result']).read_text()); model_rows = []
    for trial in training['trials']:
        if trial['mode'] not in MODES or trial['seed'] != 1729 or trial['data_condition'] != 'C100':
            continue
        name = MODES[trial['mode']] + '-C100-seed1729'
        model_rows.append({'model': name, 'mode': trial['mode'], 'seed': 1729,
                           'parameters': trial['parameters'], 'selected_step': trial['selected_step'],
                           'selected_restart_rows_seen': trial['exposure']['restart']['unique_rows_seen'],
                           'dev_ce': trial['scores']['dev']['metrics']['teacher_cross_entropy'],
                           'model_sha256': trial['sha256'], **groups[name]['overall']})
    report = {'schema': 'jungle-misty-relations-analysis-v1', 'record_date': cfg['record_date'],
              'complete': result['complete'], 'result_sha256': sha256_file(result_path),
              'verification_sha256': sha256_file(check_path), 'run_git_head': result['git_head'],
              'opening_seeds': [o['seed'] for o in openings['games']],
              'groups': groups, 'paired': paired, 'models': model_rows,
              'search_stats': checked['stats'], 'played_moves': checked['played_moves'],
              'student_pv_plies': checked['student_pv_plies'], 'nodes': result['nodes'],
              'match_seconds': result['seconds'],
              'probe_seconds': json.loads((base / 'probe.json').read_text())['seconds'],
              'verification_seconds': checked['seconds'], 'teacher_calls': 0, 'training_steps': 0,
              'scope': 'Two new openings, one fixed model seed, descriptive only; no human/Elo certification.'}
    _write(target, report)
    for name, records in [('games.csv', games), ('models.csv', model_rows)]:
        with (base / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator=chr(10))
            writer.writeheader(); writer.writerows(records)
    return report
