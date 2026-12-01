"""Namespaced standard-game transfer material; old confirmation is structure only."""
from collections import Counter
import json
import time

from . import standard_dataset as standard
from .development import sha256_file
from .standard_readiness_verification import check_random_recipe
from .standard_training_inputs import load
from .supervision_study import committed_config
from ..engine.game import Game
from ..engine.rules import Move, Position, adjudicate
from ..engine.teacher import write_json
from ..engine.teacher_v2 import audit as audit_teacher


def provenance(root, protocol):
    result = standard.provenance(root, protocol)
    path = root / 'src/jungle_nnue/data/transfer_dataset.py'
    result['code_sha256'][path.relative_to(root).as_posix()] = sha256_file(path)
    return result


def episode_namespace(recipe):
    namespace = recipe.get('namespace', recipe.get('id_prefix'))
    if recipe.get('namespace', namespace) != recipe.get('id_prefix', namespace):
        raise ValueError('conflicting transfer namespace fields')
    return namespace


def namespace_games(games, recipe):
    namespace = episode_namespace(recipe)
    if not namespace or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-_' for c in namespace):
        raise ValueError('invalid transfer episode namespace')
    if len(recipe['profiles']) != 8 or len(games) != 48:
        raise ValueError('transfer batch requires eight profiles and six games each')
    for pi, profile in enumerate(recipe['profiles']):
        for index in range(6):
            episode = games[pi * 6 + index]
            if (episode['id'] != f'p{pi}-g{index}' or episode['profile'] != profile
                    or episode['seed'] != recipe['seed'] + pi * 100 + index):
                raise ValueError('generated episode identity differs')
            episode['id'] = namespace + episode['id']
    return games


def protected_families(root, cfg):
    protected = standard.protected_families(root, cfg)
    old = json.loads((root / cfg['inputs']['old_standard_package']['path']).read_text())
    for episode in old['games']:
        protected.update(standard.family(p) for p in Game.replay(episode['log']).positions)
    # Read only saved positions. In particular, do not open old prepared labels.
    protected.update(standard.family(Position.from_dict(c['position'])) for c in old['candidates'])
    return protected


def verify_generation(package, recipe):
    turns = standard.verify_generation(package)
    namespace = episode_namespace(recipe)
    expected = {namespace + f'p{pi}-g{i}'
                for pi in range(len(recipe['profiles'])) for i in range(6)}
    if len(package['games']) != 48 or {e['id'] for e in package['games']} != expected:
        raise ValueError('transfer episode inventory differs')
    for episode in package['games']:
        identifier = episode['id'][len(namespace):]
        pi, index = [int(v[1:]) for v in identifier.split('-')]
        role = 'train' if index < 4 else 'dev' if index == 4 else 'confirmation'
        if (episode['seed'] != recipe['seed'] + pi * 100 + index
                or episode['profile'] != recipe['profiles'][pi] or episode['role'] != role):
            raise ValueError('transfer seed, policy, or assigned role differs')
        check_random_recipe(episode, recipe)
    if len({c['id'] for c in package['candidates']}) != len(package['candidates']):
        raise ValueError('duplicate transfer candidate IDs')
    if any(c['episode_id'] not in expected or not c['id'].startswith(c['episode_id'] + '-t')
           for c in package['candidates']):
        raise ValueError('candidate escaped episode namespace')
    return turns


def generate(root, protocol):
    cfg = committed_config(root, protocol)
    standard.inputs(root, cfg)
    output = root / cfg['output']
    if output.exists():
        raise ValueError('preserve existing transfer generation')
    if cfg['generation']['anchors_per_game'] != 6:
        raise ValueError('transfer generation requires six metadata anchors')
    frozen = standard.FrozenEvaluator.load(root / cfg['inputs']['frozen_f1']['path'],
                                           cfg['inputs']['frozen_f1']['sha256'])
    output.mkdir(parents=True)
    tick = time.perf_counter()
    games = namespace_games(standard.generate_games(cfg, frozen), cfg['generation'])
    candidates, decisions = standard.natural_candidates(games, cfg)
    plan = standard.split_plan(games, candidates, protected_families(root, cfg),
                               cfg['generation']['public_prefix_plies'])
    package = {'schema': 'jungle-standard-dataset-candidates-v1', 'games': games,
               'candidates': candidates, 'decisions': decisions, 'split_plan': plan}
    write_json(output / 'package.json', package)
    turns = verify_generation(package, cfg['generation'])
    report = {**provenance(root, protocol), 'package_sha256': sha256_file(output / 'package.json'),
              'elapsed_seconds': time.perf_counter() - tick, 'games': len(games),
              'independent_turns': turns, 'roles': plan['roles'], 'quarantined': plan['quarantined'],
              'terminals': dict(Counter(e['log']['result']['reason'] for e in games)),
              'training_started': False, 'old_confirmation_labels_opened': False}
    write_json(output / 'generation.json', report)
    return report


def bound_package(root, cfg):
    output = root / cfg['output']
    binding = cfg['inputs']['generated_package']
    if (root / binding['path']).resolve() != (output / 'package.json').resolve():
        raise ValueError('generated package binding points outside this transfer batch')
    standard.inputs(root, cfg)
    generation = json.loads((output / 'generation.json').read_text())
    if generation['package_sha256'] != binding['sha256']:
        raise ValueError('generation identity differs from label protocol')
    for path, expected in generation['code_sha256'].items():
        if sha256_file(root / path) != expected:
            raise ValueError('generation implementation changed before labeling')
    return json.loads((output / 'package.json').read_text())


def run_labels(root, protocol):
    cfg = committed_config(root, protocol)
    package = bound_package(root, cfg)
    output = root / cfg['output']
    teacher = standard.native_config(root, cfg)
    names = ('cost-gate.json', 'anchors-binding.json', 'children-binding.json',
             'expanded-package.json', 'labels.json')
    if any((output / name).exists() for name in names) or any(
            (root / teacher['output'] / (cfg['teacher_batch_name'] + '-' + name)).exists()
            for name in ('anchors', 'children')):
        raise ValueError('preserve previous transfer labeling attempt')
    if any(package['split_plan']['roles'][r]['components'] < cfg['gates']['min_components'][r]
           for r in ('train', 'dev', 'confirmation')):
        raise ValueError('transfer structural gate failed before teacher calls')
    episodes = {e['id']: e for e in package['games']}
    candidates = standard.retained(package, 'anchor')
    pilot = json.loads((root / cfg['inputs']['cost_pilot']['path']).read_text())
    anchors = sum(adjudicate(Position.from_dict(c['position'])) is None for c in candidates)
    child_count = sum(adjudicate(Position.from_dict(c['position'])) is None
                      for c in standard.retained(package) if c['kind'] != 'anchor')
    overhead = 3 * max(1., pilot['elapsed_seconds'] - sum(
        c['root_seconds'] + c['recommend_seconds'] for c in pilot['comparisons']))
    forecast = {'anchor_seconds': 2 * pilot['recommend_max_seconds'] * anchors + overhead,
                'child_seconds': 2 * pilot['root_max_seconds'] * (child_count + anchors) + overhead,
                'max_extra_recommendations': anchors, 'selection': 'metadata only, no label pruning'}
    write_json(output / 'cost-gate.json', forecast)
    if (forecast['anchor_seconds'] > cfg['limits']['anchor_seconds']
            or forecast['child_seconds'] > cfg['limits']['child_seconds']):
        raise ValueError('transfer teacher cost gate failed; preserve forecast')
    requests = [standard.request(c, episodes[c['episode_id']], 'recommend') for c in candidates]
    result, responses = standard.batch(root, teacher, cfg['teacher_batch_name'] + '-anchors',
                                       requests, cfg['limits']['anchor_seconds'])
    write_json(output / 'anchors-binding.json', {
        'batch_path': teacher['output'] + '/' + cfg['teacher_batch_name'] + '-anchors',
        'package_sha256': sha256_file(output / 'package.json'), **provenance(root, protocol)})
    if not result['complete']:
        raise ValueError('transfer anchor batch incomplete; preserve transport')
    by_id = {r['id']: r for r in responses}
    added = []
    for candidate in candidates:
        move = by_id[candidate['id']]['chosen_move']
        existing = [c['move'] for c in package['candidates'] if c['parent_id'] == candidate['id']]
        if move is None or move in existing:
            continue
        game = Game(Position.from_dict(candidate['position']))
        game.push(Move(*move))
        new = {**candidate, 'id': candidate['id'] + '-teacher', 'kind': 'teacher-recommendation',
               'parent_id': candidate['id'], 'move': move, 'position': game.position.to_dict()}
        added.append(new)
        next(d for d in package['decisions'] if d['parent_id'] == candidate['id'])['children'].append(new['id'])
    package['candidates'] += added
    package['split_plan'] = standard.split_plan(package['games'], package['candidates'],
                                               protected_families(root, cfg),
                                               cfg['generation']['public_prefix_plies'])
    write_json(output / 'expanded-package.json', package)
    if any(package['split_plan']['roles'][r]['components'] < cfg['gates']['min_components'][r]
           for r in ('train', 'dev', 'confirmation')):
        raise ValueError('new recommendation invalidated protected split support')
    children = [c for c in standard.retained(package) if c['kind'] != 'anchor']
    requests = [standard.request(c, episodes[c['episode_id']], 'root') for c in children]
    result, responses = standard.batch(root, teacher, cfg['teacher_batch_name'] + '-children',
                                       requests, cfg['limits']['child_seconds'])
    write_json(output / 'children-binding.json', {
        'batch_path': teacher['output'] + '/' + cfg['teacher_batch_name'] + '-children',
        'package_sha256': sha256_file(output / 'expanded-package.json'), **provenance(root, protocol)})
    if not result['complete']:
        raise ValueError('transfer child batch incomplete; preserve transport')
    report = {'anchor_requests': len(candidates), 'child_requests': len(children),
              'added_recommendations': len(added), 'roles': package['split_plan']['roles'],
              'child_seconds': result['elapsed_seconds'], 'confirmation_teacher_scored': False}
    write_json(output / 'labels.json', report)
    return report


def labels(root, protocol):
    return run_labels(root, protocol)


def same_inventory(package, decisions):
    candidates = {c['id']: c for c in package['candidates']}
    for decision in decisions:
        inventories = {tuple(sorted(p for p in candidates[i]['position']['board'] if p))
                       for i in decision['children']}
        decision['same_inventory'] = len(inventories) == 1
    return decisions


def prepare(root, protocol):
    cfg = committed_config(root, protocol)
    bound_package(root, cfg)
    output = root / cfg['output']
    if (output / 'prepared').exists() or (output / 'preparation.json').exists():
        raise ValueError('preserve existing prepared transfer material')
    package = json.loads((output / 'expanded-package.json').read_text())
    plan = standard.split_plan(package['games'], package['candidates'], protected_families(root, cfg),
                               cfg['generation']['public_prefix_plies'])
    if plan != package['split_plan']:
        raise ValueError('transfer split changed before preparation')
    report = standard.prepare(root, protocol)
    decision_path = output / 'prepared/decisions.json'
    decisions = same_inventory(package, json.loads(decision_path.read_text()))
    write_json(decision_path, decisions)
    manifest_path = output / 'prepared/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['protocol'] = provenance(root, protocol)
    manifest['decisions_sha256'] = sha256_file(decision_path)
    write_json(manifest_path, manifest)
    report['manifest_sha256'] = sha256_file(manifest_path)
    report['same_inventory_decisions'] = sum(d['same_inventory'] for d in decisions)
    report['old_confirmation_labels_opened'] = False
    write_json(output / 'preparation.json', report)
    return report


def verify_labels(root, protocol):
    """Recompute new saved evidence only; no teacher or model calls."""
    cfg = committed_config(root, protocol)
    generated = bound_package(root, cfg)
    output = root / cfg['output']
    destination = output / 'audit.json'
    if destination.exists():
        raise ValueError('preserve previous transfer verification')
    tick = time.perf_counter()
    package = json.loads((output / 'expanded-package.json').read_text())
    turns = verify_generation(package, cfg['generation'])
    plan = standard.split_plan(package['games'], package['candidates'], protected_families(root, cfg),
                               cfg['generation']['public_prefix_plies'])
    if plan != package['split_plan']:
        raise ValueError('transfer saved split plan differs')
    candidates = {c['id']: c for c in package['candidates']}
    episodes = {e['id']: e for e in package['games']}
    responses = {}
    replay_turns = pv_halfmoves = response_count = 0
    for name in ('anchors', 'children'):
        binding = json.loads((output / (name + '-binding.json')).read_text())
        path = output / ('package.json' if name == 'anchors' else 'expanded-package.json')
        if binding['package_sha256'] != sha256_file(path):
            raise ValueError('transfer batch package binding differs')
        requests, values, result = standard.read_batch(root, binding)
        if len(requests) != len(values) or len({r['id'] for r in values}) != len(values):
            raise ValueError('transfer native response inventory differs')
        expected_candidates = (standard.retained(generated, 'anchor') if name == 'anchors'
                               else [c for c in standard.retained(package) if c['kind'] != 'anchor'])
        expected_requests = [standard.request(c, episodes[c['episode_id']],
                                             'recommend' if name == 'anchors' else 'root')
                             for c in expected_candidates]
        if requests != expected_requests:
            raise ValueError('transfer native request membership differs')
        for request, response in zip(requests, values):
            if request['id'] != response['id']:
                raise ValueError('transfer native response order differs')
            candidate = candidates[request['id']]
            episode = episodes[candidate['episode_id']]
            if episode['role'] == 'confirmation':
                raise ValueError('transfer confirmation was scored')
            expected = standard.request(candidate, episode, 'recommend' if name == 'anchors' else 'root')
            if request != expected:
                raise ValueError('transfer request lineage differs')
            checked = audit_teacher(request, response, independent=True)
            replay_turns += checked['replayed_turns']
            pv_halfmoves += checked['pv_halfmoves_audited']
            response_count += 1
            responses[request['id']] = response
            if time.perf_counter() - tick > cfg['limits'].get('verification_seconds', 600):
                raise ValueError('transfer saved-output verification budget exceeded')
    expected_rows, expected_decisions = standard.build_rows(package, responses)
    same_inventory(package, expected_decisions)
    manifest = json.loads((output / 'prepared/manifest.json').read_text())
    if manifest['package_sha256'] != sha256_file(output / 'expanded-package.json'):
        raise ValueError('transfer manifest package changed')
    if set(manifest['splits']) != {'train', 'dev'}:
        raise ValueError('transfer manifest contains an unauthorized split')
    row_count = 0
    for split, item in manifest['splits'].items():
        path = root / item['path']
        if sha256_file(path) != item['sha256'] or path.stat().st_size != item['bytes']:
            raise ValueError('transfer prepared split changed')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if rows != [r for r in expected_rows if r['split'] == split] or len(rows) != item['rows']:
            raise ValueError('transfer observation, labels, weights, or split differ')
        row_count += len(rows)
    decision_path = output / 'prepared/decisions.json'
    if (sha256_file(decision_path) != manifest['decisions_sha256']
            or json.loads(decision_path.read_text()) != expected_decisions):
        raise ValueError('transfer decision perspective or inventory differs')
    confirmation_path = output / 'prepared/confirmation-structure.json'
    if sha256_file(confirmation_path) != manifest['confirmation_structure_sha256']:
        raise ValueError('transfer confirmation structure changed')
    confirmation = json.loads(confirmation_path.read_text())
    expected_confirmation = [c for c in package['candidates']
                             if plan['assignments'].get(c['episode_id'], {}).get('role') == 'confirmation']
    if confirmation != expected_confirmation or any(set(c) != {
            'id', 'episode_id', 'slot', 'kind', 'parent_id', 'move', 'position'} for c in confirmation):
        raise ValueError('transfer confirmation membership or label boundary differs')
    loaded = load(root, manifest)
    gates = {'components': all(plan['roles'][r]['components'] >= n
                               for r, n in cfg['gates']['min_components'].items()),
             'labeled_rows': row_count >= cfg['gates']['min_rows'],
             'decision_groups': len(expected_decisions) >= cfg['gates']['min_decisions'],
             'informative_decisions': sum(d['same_inventory'] and d['all_children_nonterminal']
                                         and d['gap'] >= .05 for d in expected_decisions)
             >= cfg['gates']['min_informative_decisions']}
    report = {'schema': 'jungle-transfer-dataset-verification-v1', 'passed': True,
              'independent_generation_turns': turns, 'certified_replayed_turns': replay_turns,
              'independent_pv_halfmoves': pv_halfmoves, 'response_count': response_count,
              'rows_audited': row_count, 'training_rows': {k: len(v) for k, v in loaded.items()},
              'roles': plan['roles'], 'confirmation_structural_rows': len(confirmation),
              'same_inventory_decisions': sum(d['same_inventory'] for d in expected_decisions),
              'gates': gates, 'ready_for_training': all(gates.values()),
              'manifest_sha256': sha256_file(output / 'prepared/manifest.json'),
              'protocol_sha256': sha256_file(protocol), 'elapsed_seconds': time.perf_counter() - tick,
              'old_confirmation_labels_opened': False, 'confirmation_teacher_scored': False,
              'optimization_steps': 0}
    write_json(destination, report)
    return report
