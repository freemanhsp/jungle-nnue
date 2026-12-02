"""Bounded, metadata-selected ordinary/search-leaf pools; never scores labels.

Generation uses the old frozen F1 for games and a separately bound C evaluator
for leaf sampling.  The unchanged search publishes only completed iterations.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import time

from . import standard_dataset as standard
from .development import sha256_file
from .grouping import GameGroups
from .supervision_study import committed_config
from ..engine.evaluation import FrozenEvaluator, handcrafted
from ..engine.game import Game
from ..engine.rules import Move, Position, adjudicate, initial_position, legal_moves
from ..engine.search import MATE, search
from ..engine.teacher import write_json
from ..engine.verification import digest, independent_moves, independent_outcome, independent_play, replay

SCHEMA = 'jungle-search-leaf-candidates-v1'
PROFILES = [['random', 'random'], ['hand', 'hand'], ['f1', 'hand'], ['hand', 'f1']]


def anchors(game: Game, limit: int = 8, prefix: int = 16) -> list[int]:
    """Pick nonterminal post-prefix endpoints/material/capture/length metadata."""
    end = len(game.moves) - int(adjudicate(game.position) is not None)
    valid = range(prefix + 1, end + 1)
    if not valid:
        return []
    priorities = [end, end - 1]
    for pieces in (8, 12):
        priorities.append(next((i for i in valid if sum(v != 0 for v in game.positions[i].board) <= pieces), end))
    captures = [i for i in valid if game.positions[i].no_capture == 0]
    if captures:
        priorities += [captures[0], captures[-1]]
    priorities += [prefix + 1] + [round(prefix + 1 + (end - prefix - 1) * q) for q in (.15, .35, .55, .75, .9)]
    priorities += [32, 64, 96, 128, 192, 256] + list(valid)
    selected = []
    for slot in priorities:
        if slot in valid and slot not in selected:
            selected.append(slot)
        if len(selected) >= limit:
            break
    return sorted(selected)


def metadata(position: dict) -> dict:
    count = sum(v != 0 for v in position['board'])
    return {'piece_count': count, 'piece_bin': '1-8' if count <= 8 else '9-12' if count <= 12 else '13-16',
            'phase': '17-63' if position['ply'] < 64 else '64-127' if position['ply'] < 128 else '128+'}


def _check_deadline(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise TimeoutError('search-leaf generation deadline')


def _two_ply_paths(root: dict, deadline=None) -> dict[str, list]:
    """Independent complete-state oracle, without search or engine move code."""
    paths = defaultdict(list)
    for first in independent_moves(root):
        _check_deadline(deadline)
        child = independent_play(root, first)
        if independent_outcome(child) is not None:
            continue
        for second in independent_moves(child):
            leaf = independent_play(child, second)
            if independent_outcome(leaf) is None:
                paths[digest(leaf)].append((tuple(first), tuple(second)))
    return paths


def collect_leaves(root: Position, evaluator, *, seed: int, max_nodes: int = 100000, deadline=None) -> dict:
    """Observe real evaluator calls; recover unique legal full-state paths.

    No value is used to select a leaf.  Ambiguous complete-state paths are
    excluded instead of inventing a history the callback cannot identify.
    """
    calls = []
    depth_one_calls = 0

    def recorded(position):
        nonlocal depth_one_calls
        _check_deadline(deadline)
        if position.ply == root.ply + 2:
            calls.append(position.to_dict())
        elif position.ply == root.ply + 1:
            depth_one_calls += 1
        else:
            raise ValueError('unexpected search evaluator depth')
        return evaluator(position)

    result = search(root, recorded, max_depth=2, max_nodes=max_nodes)
    evidence = {'search': result.to_dict(), 'depth_one_calls_ignored': depth_one_calls,
                'depth_two_calls': len(calls), 'ambiguous_paths_excluded': 0, 'leaves': [], 'selected': None}
    if result.completed_depth != 2:
        evidence['discarded_incomplete_calls'] = len(calls)
        return evidence
    paths = _two_ply_paths(root.to_dict(), deadline)
    counts = Counter(digest(p) for p in calls)
    states = {digest(p): p for p in calls}
    pv = [m.to_list() for m in result.pv]
    for identity in sorted(states):
        position = states[identity]
        matches = paths.get(identity, [])
        if not matches:
            raise ValueError('actual evaluation call has no independent complete-state path')
        if len(matches) != 1:
            evidence['ambiguous_paths_excluded'] += 1
            continue
        path = [list(m) for m in matches[0]]
        restored = root.to_dict()
        for move in path:
            restored = independent_play(restored, move)
        if restored != position or independent_outcome(restored) is not None:
            raise ValueError('leaf path or terminal classification differs')
        evidence['leaves'].append({'position': position, 'path': path, 'state_sha256': identity,
                                   'call_count': counts[identity], 'on_pv': path == pv, **metadata(position)})
    root_meta = metadata(root.to_dict())
    eligible = [leaf for leaf in evidence['leaves']
                if leaf['piece_bin'] == root_meta['piece_bin'] and leaf['phase'] == root_meta['phase']]
    if eligible:
        evidence['selected'] = min(eligible, key=lambda leaf: hashlib.sha256(
            f"{seed}:{leaf['state_sha256']}".encode()).digest())['state_sha256']
    evidence['matching_leaves'] = len(eligible)
    return evidence


def _candidate(identifier, episode, slot, root, position, kind, arm, path, parent=None, move=None):
    return {'id': identifier, 'episode_id': episode['id'], 'slot': slot, 'kind': kind,
            'parent_id': parent, 'move': move, 'path': path, 'root_position': root,
            'position': position, 'arm': arm, **metadata(position)}


def candidate_pool(games, evaluator, recipe, *, deadline=None):
    candidates, decisions, pools = [], [], []
    for episode in games:
        game = Game.replay(episode['log'])
        for anchor_index, slot in enumerate(episode['anchor_slots']):
            _check_deadline(deadline)
            root = game.positions[slot].to_dict()
            identifier = episode['id'] + f'-t{slot}'
            candidates.append(_candidate(identifier, episode, slot, root, root, 'anchor', 'O', []))
            sampled = collect_leaves(game.positions[slot], evaluator, seed=recipe['seed'] + episode['seed'] * 1000 + slot,
                                     max_nodes=recipe['search_nodes'], deadline=deadline)
            pools.append({'parent_id': identifier, 'episode_id': episode['id'], 'slot': slot, **sampled})
            if sampled['selected'] is not None:
                leaf = next(p for p in sampled['leaves'] if p['state_sha256'] == sampled['selected'])
                c = _candidate(identifier + '-L', episode, slot, root, leaf['position'], 'search-leaf', 'L',
                               leaf['path'], identifier)
                c.update({'on_pv': leaf['on_pv'], 'call_count': leaf['call_count']})
                candidates.append(c)
            if episode['role'] == 'train' or anchor_index >= recipe.get('decision_anchors_per_game', 4):
                continue
            actual = game.moves[slot]
            alternatives = [m for m in legal_moves(game.positions[slot]) if m != actual]
            rng = random.Random(episode['seed'] * 1000 + slot)
            moves = [actual] + rng.sample(alternatives, min(1, len(alternatives)))
            ids = []
            for index, move in enumerate(moves):
                child = independent_play(root, move.to_list())
                child_id = identifier + f'-b{index}'
                candidates.append(_candidate(child_id, episode, slot, root, child,
                    'natural' if index == 0 else 'uniform-alternative', 'decision', [move.to_list()],
                    identifier, move.to_list()))
                ids.append(child_id)
            decisions.append({'parent_id': identifier, 'episode_id': episode['id'], 'children': ids})
    return candidates, decisions, pools


def request(candidate, episode, mode='root', visits=64):
    """Bind the original game prefix plus the entire independent branch path."""
    if candidate['episode_id'] != episode['id'] or type(candidate['slot']) is not int:
        raise ValueError('request episode/slot differs')
    slot = candidate['slot']
    records = episode['log']['moves']
    if not 0 <= slot <= len(records):
        raise ValueError('request slot outside game')
    root = candidate['root_position']
    root_hash = digest(episode['log']['initial']) if slot == 0 else records[slot - 1]['position_sha256']
    if digest(root) != root_hash:
        raise ValueError('request root history binding differs')
    restored = root
    for move in candidate['path']:
        restored = independent_play(restored, move)
    if restored != candidate['position']:
        raise ValueError('request full path/state differs')
    return {'id': candidate['id'], 'initial': episode['log']['initial'],
            'moves': [r['move'] for r in records[:slot]] + candidate['path'], 'visits': visits, 'mode': mode}


def _episode_families(episode, candidates, pools, prefix=16):
    states = replay(episode['log'])
    families = {standard.family(Position.from_dict(p)) for p in states[prefix + 1:]}
    for item in [*candidates, *pools]:
        if item['episode_id'] != episode['id']:
            continue
        root = states[item['slot']]
        branches = item.get('leaves', []) if 'leaves' in item else [item]
        for branch in branches:
            state = root
            if state['ply'] > prefix:
                families.add(standard.family(Position.from_dict(state)))
            for move in branch['path']:
                state = independent_play(state, move)
                if state['ply'] > prefix:
                    families.add(standard.family(Position.from_dict(state)))
            if state != branch['position']:
                raise ValueError('graph branch state differs')
    return families


def split_plan(games, candidates, pools, protected, prefix=16):
    """Use the old plan format, protecting every pool leaf and path midpoint."""
    graph = GameGroups(); episode_families = {}; historical_hits = {}
    for episode in games:
        families = _episode_families(episode, candidates, pools, prefix)
        if not families:
            raise ValueError('episode has no post-prefix family')
        episode_families[episode['id']] = families
        historical_hits[episode['id']] = len(families & protected)
        for identity in sorted(families):
            graph.add(episode['id'], identity)
    priorities = {'train': 0, 'dev': 1, 'confirmation': 2}
    by_id = {e['id']: e for e in games}; assignments = {}; quarantined = {}
    for group, members in graph.components().items():
        highest = max(priorities[by_id[m]['role']] for m in members)
        historical_component = any(historical_hits[m] for m in members)
        for member in members:
            reason = 'historical_family' if historical_component else 'cross_role_component' if priorities[by_id[member]['role']] < highest else None
            if reason:
                quarantined[member] = reason
            else:
                assignments[member] = {'group_id': group, 'role': by_id[member]['role']}
    roles = {r: set() for r in priorities}
    for episode, assignment in assignments.items():
        roles[assignment['role']].update(episode_families[episode])
    overlaps = {a + '__' + b: len(roles[a] & roles[b]) for a in roles for b in roles if a < b}
    if any(overlaps.values()) or any(roles[r] & protected for r in roles):
        raise ValueError('full-pool split protection failed')
    return {'assignments': assignments, 'quarantined': quarantined, 'historical_hits': historical_hits,
            'post_prefix_components': graph.report(), 'overlap_families': overlaps,
            'roles': {r: {'episodes': sum(a['role'] == r for a in assignments.values()),
                          'components': len({a['group_id'] for a in assignments.values() if a['role'] == r}),
                          'families': len(roles[r])} for r in priorities},
            'public_prefix_exception': f'common standard root and first {prefix} complete turns; no rows before turn {prefix + 1}'}


def select_training(package, config):
    """One common metadata-only group ordering, paired rows and uniform fallback."""
    assignments = package['split_plan']['assignments']
    episodes = {e['id']: e for e in package['games']}
    ordinary = {c['id']: c for c in package['candidates'] if c['arm'] == 'O'}
    pairs = defaultdict(list)
    for c in package['candidates']:
        assignment = assignments.get(c['episode_id'], {})
        if c['arm'] != 'L' or assignment.get('role') != 'train':
            continue
        o = ordinary[c['parent_id']]
        if (o['piece_bin'], o['phase'], o['slot']) != (c['piece_bin'], c['phase'], c['slot']):
            raise ValueError('paired metadata strata differ')
        pairs[assignment['group_id']].append((o, c))
    def order(pair):
        o = pair[0]; e = episodes[o['episode_id']]
        return e.get('round_index', e['seed']), e.get('profile_index', 0), e['id'], o['slot'], o['id']
    maximum = config.get('max_components', 64)
    minimum = config.get('min_components', maximum)
    per_group = config.get('rows_per_component', 8)
    fallback = config.get('fallback_rows_per_component', 6)
    if not 1 <= minimum <= maximum or not 1 <= fallback <= per_group <= 8:
        raise ValueError('invalid uniform training selection limits')
    eligible = [g for g in pairs if len(pairs[g]) >= per_group]
    if len(eligible) < minimum:
        per_group = fallback
        eligible = [g for g in pairs if len(pairs[g]) >= per_group]
    groups = sorted(eligible, key=lambda g: min(order(pair) for pair in pairs[g]))[:maximum]
    selected = {'O': [], 'L': []}
    for group in groups:
        for o, leaf in sorted(pairs[group], key=order)[:per_group]:
            selected['O'].append(o['id']); selected['L'].append(leaf['id'])
    return {'groups': groups, 'rows_per_component': per_group, 'candidate_ids': selected,
            'eligible_components': len(eligible), 'components': len(groups),
            'ready': len(groups) >= minimum, 'minimum_components': minimum,
            'selection': 'predeclared seed round/profile/slot; paired broad metadata; no teacher or error filtering'}


def _read(root, cfg, key):
    item = cfg['inputs'][key]
    path = root / item['path']
    if sha256_file(path) != item['sha256']:
        raise ValueError('protected input changed: ' + item['path'])
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def protected_families(root, cfg):
    """Read only bound structural packages/logs/path tables, never old labels."""
    protected = standard.protected_families(root, cfg)
    def record(value):
        if isinstance(value, list):
            for item in value:
                record(item)
        elif isinstance(value, dict):
            if value.get('schema') == 'jungle-game-v1':
                protected.update(standard.family(Position.from_dict(p)) for p in replay(value))
                return
            if value.get('schema') == 'jungle-position-v1':
                protected.add(standard.family(Position.from_dict(value)))
                return
            for key, child in value.items():
                if key not in ('target_wld', 'probabilities', 'scores', 'labels', 'model', 'state_dict'):
                    record(child)
    for key in cfg.get('protected_packages', []):
        record(_read(root, cfg, key))
    for key in cfg.get('protected_records', []):
        document = _read(root, cfg, key)
        record(document)
        if isinstance(document, dict):
            for game in document.get('games', []):
                if isinstance(game, dict) and 'path' in game and 'sha256' in game:
                    path = root / game['path']
                    if sha256_file(path) != game['sha256']:
                        raise ValueError('protected game log changed')
                    record(json.loads(path.read_text()))
    for pair in cfg.get('protected_path_sets', []):
        cases = _read(root, cfg, pair['cases'])
        tables = _read(root, cfg, pair['tables'])
        by_id = {c['id']: c['position'] for c in cases}
        for table in tables:
            root_state = by_id[table['case']]
            protected.add(standard.family(Position.from_dict(root_state)))
            for row in table['rows']:
                state = root_state
                for move in row['pv']:
                    state = independent_play(state, move)
                    protected.add(standard.family(Position.from_dict(state)))
    return protected


def verify_generation(package):
    if package['schema'] != SCHEMA:
        raise ValueError('unknown leaf package schema')
    by_episode = {e['id']: e for e in package['games']}
    if len(by_episode) != len(package['games']):
        raise ValueError('duplicate episode identity')
    ids = [c['id'] for c in package['candidates']]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate candidate identity')
    count = 0
    for episode in package['games']:
        if episode['log']['initial'] != initial_position().to_dict():
            raise ValueError('nonstandard game initial state')
        states = replay(episode['log']); count += len(states) - 1
        if independent_outcome(states[-1]) is None:
            raise ValueError('incomplete generated game')
        if any(slot <= 16 or slot >= len(states) - 1 for slot in episode['anchor_slots']):
            raise ValueError('public-prefix or terminal anchor')
        recipe = package.get('generation_recipe')
        if recipe is not None:
            index = episode['round_index']; pi = episode['profile_index']; counts = recipe['games_per_profile']
            role = 'train' if index < counts['train'] else 'dev' if index < counts['train'] + counts['dev'] else 'confirmation'
            if (episode['id'] != f'sl1-p{pi}-g{index}' or episode['seed'] != recipe['seed'] + pi * 10000 + index
                    or episode['profile'] != recipe['profiles'][pi] or episode['role'] != role):
                raise ValueError('generation episode identity/recipe differs')
            if episode['anchor_slots'] != anchors(Game.replay(episode['log']), recipe['anchors_per_game']):
                raise ValueError('nonterminal metadata anchors differ')
            if len(episode['turns']) != len(states) - 1:
                raise ValueError('generation turn evidence count differs')
            rng = random.Random(episode['seed'])
            for state, row, turn in zip(states, episode['log']['moves'], episode['turns']):
                policy = episode['profile'][0 if state['side'] == 1 else 1]
                random_action = state['ply'] < 16 or policy == 'random' or rng.random() < recipe['epsilon']
                if turn['policy'] != policy:
                    raise ValueError('generation side/policy differs')
                if random_action:
                    if turn['action'] != 'random' or turn['search'] is not None or list(rng.choice(independent_moves(state))) != row['move']:
                        raise ValueError('independent seeded exploration differs')
                else:
                    result = turn['search']
                    if (turn['action'] != policy + '-depth2' or result['move'] != row['move'] or not result['pv']
                            or result['pv'][0] != row['move'] or result['nodes'] > recipe['search_nodes']):
                        raise ValueError('generation search evidence differs')
                    if result['completed_depth'] != 2 and not (result['stop_reason'] == 'proven_win' and result['value'] >= MATE - 2):
                        raise ValueError('partial search supplied game move')
                    pv_state = state
                    for move in result['pv']:
                        pv_state = independent_play(pv_state, move)
        for c in package['candidates']:
            if c['episode_id'] != episode['id']:
                continue
            if c['root_position'] != states[c['slot']]:
                raise ValueError('candidate original history state differs')
            if c['slot'] not in episode['anchor_slots'] or any(c[k] != v for k, v in metadata(c['position']).items()):
                raise ValueError('candidate anchor/metadata differs')
            req = request(c, episode)
            if len(req['moves']) != c['slot'] + len(c['path']):
                raise ValueError('full teacher path truncated')
            if c['arm'] in ('O', 'L') and independent_outcome(c['position']) is not None:
                raise ValueError('terminal ordinary/leaf training candidate')
            if c['arm'] == 'O' and c['path'] or c['arm'] == 'L' and len(c['path']) != 2:
                raise ValueError('candidate arm/path differs')
            if c['arm'] == 'decision' and (len(c['path']) != 1 or c['path'][0] != c['move']):
                raise ValueError('one-step decision lineage differs')
        for pool in package['leaf_pools']:
            if pool['episode_id'] != episode['id']:
                continue
            if pool['search']['completed_depth'] != 2 and pool['leaves']:
                raise ValueError('partial iteration leaked leaves')
            selected = [c for c in package['candidates'] if c['arm'] == 'L' and c['parent_id'] == pool['parent_id']]
            if len(selected) != int(pool['selected'] is not None):
                raise ValueError('selected leaf count differs from pool')
            if selected and digest(selected[0]['position']) != pool['selected']:
                raise ValueError('candidate is not the preselected pool leaf')
            for leaf in pool['leaves']:
                state = states[pool['slot']]
                if len(leaf['path']) != 2:
                    raise ValueError('pool leaf depth differs')
                for move in leaf['path']:
                    state = independent_play(state, move)
                if state != leaf['position'] or digest(state) != leaf['state_sha256'] or independent_outcome(state) is not None:
                    raise ValueError('pool independent full-state replay differs')
                if leaf['on_pv'] != (leaf['path'] == pool['search']['pv']) or leaf['call_count'] < 1:
                    raise ValueError('pool call/PV evidence differs')
    if any(c['episode_id'] not in by_episode for c in package['candidates']):
        raise ValueError('candidate refers to missing episode')
    if 'training_recipe' in package and select_training(package, package['training_recipe']) != package['training_selection']:
        raise ValueError('paired metadata training selection differs')
    return count


def generate(root, protocol):
    root, protocol = Path(root).resolve(), Path(protocol).resolve()
    cfg = committed_config(root, protocol)
    standard.inputs(root, cfg)
    if 'teacher_check' in cfg['inputs'] and not _read(root, cfg, 'teacher_check')['passed']:
        raise ValueError('direct tactical-leaf teacher qualification failed')
    recipe = cfg['generation']; sampling = cfg['sampling']
    if recipe['profiles'] != PROFILES or recipe['public_prefix_plies'] != 16 or recipe['anchors_per_game'] != 8 or recipe['epsilon'] != .2:
        raise ValueError('unapproved leaf generation recipe')
    if recipe['games_per_profile'] != {'train': 24, 'dev': 8, 'confirmation': 8}:
        raise ValueError('unapproved leaf role inventory')
    if not 0 < cfg['limits']['generation_seconds'] <= 1200 or sampling.get('max_depth', 2) != 2:
        raise ValueError('leaf generation depth/time budget differs')
    output = root / cfg['output']; output.mkdir(parents=True, exist_ok=False)
    tick = time.perf_counter(); deadline = tick + cfg['limits']['generation_seconds']
    frozen = FrozenEvaluator.load(root / cfg['inputs']['frozen_f1']['path'], cfg['inputs']['frozen_f1']['sha256'])
    from ..method_transfer import Evaluator
    sampler_item = cfg['inputs']['frozen_c']
    if sampler_item['seed'] != 1729 or sampler_item.get('model_condition', sampler_item['condition']) != 'scale-C':
        raise ValueError('sampling C seed differs')
    sampler = Evaluator(root, sampler_item)
    counts = recipe['games_per_profile']; total = sum(counts.values()); games = []
    for profile_index, profile in enumerate(recipe['profiles']):
        for index in range(total):
            seed = recipe['seed'] + profile_index * 10000 + index
            rng = random.Random(seed); game = Game(initial_position()); turns = []
            role = 'train' if index < counts['train'] else 'dev' if index < counts['train'] + counts['dev'] else 'confirmation'
            identifier = f'sl1-p{profile_index}-g{index}'
            while adjudicate(game.position) is None:
                _check_deadline(deadline)
                p = game.position; policy = profile[0 if p.side == 1 else 1]; result = None
                if p.ply < 16 or policy == 'random' or rng.random() < recipe['epsilon']:
                    move = rng.choice(legal_moves(p)); action = 'random'
                else:
                    result = search(p, handcrafted if policy == 'hand' else frozen, max_depth=2, max_nodes=recipe['search_nodes'])
                    if result.completed_depth != 2 and not (result.stop_reason == 'proven_win' and result.value >= MATE - 2):
                        raise ValueError('incomplete game generation search')
                    move = result.move; action = policy + '-depth2'
                turns.append({'policy': policy, 'action': action, 'search': None if result is None else result.to_dict()})
                game.push(move)
            games.append({'id': identifier, 'seed': seed, 'profile': profile, 'profile_index': profile_index,
                'round_index': index, 'role': role, 'log': game.to_dict(), 'turns': turns,
                'anchor_slots': anchors(game, 8)})
            write_json(output / 'generation-progress.json', {'completed_games': len(games), 'last_id': identifier})
            print('generation', identifier, role, 'plies', len(game.moves), flush=True)
    # Preserve the completed, unlabelled trajectories if the later leaf pool
    # or protection audit reaches its wall-clock boundary.
    write_json(output / 'games.json', {'schema': 'jungle-search-leaf-games-v1', 'games': games})
    candidates, decisions, pools = candidate_pool(games, sampler, sampling, deadline=deadline)
    _check_deadline(deadline)
    plan = split_plan(games, candidates, pools, protected_families(root, cfg), 16)
    package = {'schema': SCHEMA, 'games': games, 'candidates': candidates, 'decisions': decisions,
               'leaf_pools': pools, 'split_plan': plan, 'generation_recipe': recipe, 'sampling_recipe': sampling,
               'training_recipe': cfg['train_selection']}
    package['training_selection'] = select_training(package, cfg['train_selection'])
    write_json(output / 'package.json', package)
    turns = verify_generation(package)
    _check_deadline(deadline)
    provenance = standard.provenance(root, protocol)
    provenance['code_sha256'][Path(__file__).relative_to(root).as_posix()] = sha256_file(Path(__file__))
    report = {**provenance, 'package_sha256': sha256_file(output / 'package.json'),
              'games_sha256': sha256_file(output / 'games.json'),
              'games': len(games), 'roles': plan['roles'], 'quarantined': plan['quarantined'],
              'independently_replayed_moves': turns, 'training_selection': package['training_selection'],
              'depth_two_calls': sum(p['depth_two_calls'] for p in pools),
              'leaf_pool_entries': sum(len(p['leaves']) for p in pools),
              'unique_leaf_pool_states': len({leaf['state_sha256'] for p in pools for leaf in p['leaves']}),
              'candidate_arms': dict(Counter(c['arm'] for c in candidates)),
              'elapsed_seconds': time.perf_counter() - tick, 'training_started': False, 'confirmation_scored': False}
    report['generation_model'] = cfg['inputs']['frozen_f1']
    report['sampling_model'] = sampler_item
    report['artifact_bytes'] = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    if report['artifact_bytes'] > cfg['limits'].get('artifact_bytes', 1000000000):
        raise ValueError('generation artifact budget exceeded')
    write_json(output / 'generation.json', report)
    return report
