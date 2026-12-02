"""Fixed-input O/L labels and explicit component-weighted train/dev files."""
from collections import Counter
import hashlib
import json
import time

from .development import sha256_file
from .search_leaf_sampling import request
from .standard_dataset import inputs, native_config
from .standard_training_inputs import load
from .supervision_study import committed_config, provenance
from .teacher_session import TeacherSession
from ..engine.context import observation
from ..engine.decision_verification import TerminalProof
from ..engine.game import position_hash
from ..engine.rules import Position, adjudicate
from ..engine.teacher import write_json
from ..engine.teacher_v2 import label
from ..leaf_teacher_check import ask_checked, qualified_target


def request_identity(req, teacher_binding):
    value = {'request': {k: v for k, v in req.items() if k != 'id'}, 'teacher': teacher_binding}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def component_weights(rows):
    """Equal component mass, then equal observed O/L/decision strata per component."""
    counts = Counter((r['group_id'], r['arm']) for r in rows)
    strata = Counter(g for g, arm in counts)
    for row in rows:
        row['weight'] = 1 / strata[row['group_id']] / counts[row['group_id'], row['arm']]
    return rows


def binding(root, path, rows=None):
    result = {'path': path.relative_to(root).as_posix(), 'sha256': sha256_file(path), 'bytes': path.stat().st_size}
    if rows is not None:
        result['rows'] = len(rows)
    return result


def write_rows(root, path, rows):
    with path.open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
    return binding(root, path, rows)


def selected_candidates(package, confirmation=False):
    assignments = package['split_plan']['assignments']
    if confirmation:
        return [c for c in package['candidates'] if assignments.get(c['episode_id'], {}).get('role') == 'confirmation']
    train_ids = set(sum(package['training_selection']['candidate_ids'].values(), []))
    return [c for c in package['candidates']
            if c['id'] in train_ids or assignments.get(c['episode_id'], {}).get('role') == 'dev']


def rows_from_labels(package, candidates, responses, identities):
    assignments = package['split_plan']['assignments']
    episodes = {e['id']: e for e in package['games']}
    rows = []
    for c in candidates:
        p = Position.from_dict(c['position'])
        key = identities[c['id']]
        res = responses[key]
        a = assignments[c['episode_id']]
        rows.append({**observation(p, check_terminal=False), 'dataset_schema': 'jungle-standard-teacher-row-v1',
                     'id': c['id'], 'position': c['position'], 'position_sha256': position_hash(p),
                     'group_id': a['group_id'], 'episode_id': c['episode_id'], 'split': a['role'],
                     'sample_kind': c['kind'], 'arm': c['arm'], 'parent_id': c['parent_id'], 'move': c['move'],
                     'target_wld': label(res), 'weight': 1., 'request_key': key,
                     'teacher': {'target': 'exact-rule-terminal' if res['winner'] is not None else 'source-root-search-wld',
                                 'visits': 0 if res['winner'] is not None else 64, 'response_id': res['id'],
                                 'action': res['action']}, 'episode_outcome': episodes[c['episode_id']]['log']['result']})
    return rows


def decisions_from_rows(package, rows):
    by_id = {r['id']: r for r in rows}
    result = []
    for d in package['decisions']:
        if not all(i in by_id for i in d['children']):
            continue
        children = [by_id[i] for i in d['children']]
        truth = [r['target_wld'][1] - r['target_wld'][0] for r in children]
        result.append({**d, 'parent_utilities': truth, 'gap': max(truth) - min(truth),
                       'group_id': children[0]['group_id'], 'split': children[0]['split'],
                       'all_children_nonterminal': all(adjudicate(Position.from_dict(r['position'])) is None for r in children),
                       'same_inventory': len({tuple(sorted(v for v in r['position']['board'] if v)) for r in children}) == 1})
    return result


def run(root, protocol):
    cfg = committed_config(root, protocol); inputs(root, cfg)
    if not json.loads((root / cfg['inputs']['teacher_check']['path']).read_text())['passed']:
        raise ValueError('old diagnostic leaf teacher check failed')
    package = json.loads((root / cfg['inputs']['package']['path']).read_text())
    if not package['training_selection']['ready']:
        raise ValueError('minimum paired training components not met')
    for role, minimum in cfg['min_components'].items():
        if package['split_plan']['roles'][role]['components'] < minimum:
            raise ValueError('new independent role support insufficient: ' + role)
    output = root / cfg['output']; output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter(); deadline = start + cfg['limits']['seconds']
    candidates = selected_candidates(package); episodes = {e['id']: e for e in package['games']}
    requests = {c['id']: request(c, episodes[c['episode_id']]) for c in candidates}
    teacher_cfg = native_config(root, cfg)
    teacher_binding = {'protocol': cfg['inputs']['teacher_protocol']['sha256'],
                       'build': sha256_file(root / teacher_cfg['output'] / 'build.json')}
    identities = {identifier: request_identity(req, teacher_binding) for identifier, req in requests.items()}
    # First two paired TRAIN anchors of each predeclared source profile.
    train_ids = package['training_selection']['candidate_ids']
    ordinary = {c['id']: c for c in candidates if c['arm'] == 'O'}
    leaves = {c['parent_id']: c for c in candidates if c['arm'] == 'L'}
    pilot = []
    for pi in range(4):
        parents = [i for i in train_ids['O'] if episodes[ordinary[i]['episode_id']]['profile_index'] == pi][:2]
        if len(parents) != 2:
            raise ValueError('metadata pilot missing a predeclared strategy')
        for identifier in parents:
            pilot += [ordinary[identifier], leaves[identifier]]
    responses, completions = {}, []; calls = 0
    proof = TerminalProof(deadline); pilot_rows = []
    def size_check():
        used = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        if used > cfg['limits']['artifact_bytes']:
            raise ValueError('teacher label artifact budget exceeded')
    with TeacherSession(root, teacher_cfg, output / 'transport', deadline) as native:
        def obtain(c):
            nonlocal calls
            key = identities[c['id']]
            if key in responses:
                return responses[key]
            terminal = adjudicate(Position.from_dict(c['position']))
            if terminal is not None:
                res = {'id': c['id'], 'state': {'side': c['position']['side']}, 'winner': terminal.winner,
                       'action': None, 'search_stages': [], 'source': 'exact-rules;no-teacher-call'}
            else:
                if calls >= cfg['limits']['max_responses']:
                    raise ValueError('predeclared teacher response budget exceeded')
                res, changes = ask_checked(native, requests[c['id']]); calls += 1
                if changes:
                    completions.append({'request_id': c['id'], 'changes': changes})
            responses[key] = res
            return res
        for c in pilot:
            res = obtain(c); p = c['position']
            loss = proof.can_force(p, -p['side'], 2); win = proof.can_force(p, p['side'], 2)
            q = label(res)
            pilot_rows.append({'id': c['id'], 'arm': c['arm'], 'forced_loss': loss, 'forced_win': win,
                               'target_wld': q, 'qualified': qualified_target(q, loss, win)})
        pilot_result = {'passed': all(r['qualified'] for r in pilot_rows), 'rows': pilot_rows, 'proof_states': proof.states}
        write_json(output / 'new-domain-check.json', pilot_result)
        if not pilot_result['passed']:
            return {'passed': False, 'reason': 'new-domain proved target mismatch', 'pilot': pilot_result, 'calls': calls}
        for index, c in enumerate(candidates):
            obtain(c)
            if (index + 1) % 64 == 0:
                size_check()
                write_json(output / 'progress.json', {'processed_rows': index + 1, 'calls': calls, 'total_rows': len(candidates)})
                print('O/L labels', index + 1, '/', len(candidates), 'unique calls', calls, flush=True)
    compact = {k: {name: res[name] for name in ('id', 'state', 'winner', 'action')} |
               {'search_stages': [{'values': s['values']} for s in res['search_stages']]} for k, res in responses.items()}
    write_json(output / 'compact-responses.json', compact); write_json(output / 'request-identities.json', identities)
    rows = rows_from_labels(package, candidates, compact, identities)
    dev_all = [r for r in rows if r['split'] == 'dev']
    dev = component_weights([r for r in dev_all if adjudicate(Position.from_dict(r['position'])) is None])
    prepared = output / 'prepared'; prepared.mkdir()
    dev_item = write_rows(root, prepared / 'dev.jsonl', dev)
    old_manifest = json.loads((root / cfg['inputs']['old_manifest']['path']).read_text())
    old_view = {'schema': 'jungle-standard-teacher-manifest-v1',
                'splits': {'train': old_manifest['splits']['train'], 'dev': dev_item}}
    old = load(root, old_view)['train']
    levels = json.loads((root / cfg['inputs']['old_levels']['path']).read_text())
    old = [r for r in old if r['group_id'] in levels['C']]
    if len(old) != 5750 or len({r['group_id'] for r in old}) != 336:
        raise ValueError('compatible C TRAIN inventory differs')
    old_groups = {r['group_id'] for r in old}; new_groups = set(package['training_selection']['groups'])
    dev_groups = {r['group_id'] for r in dev}
    if old_groups & new_groups or (old_groups | new_groups) & dev_groups:
        raise ValueError('train/dev component identity overlap')
    manifest = {'schema': 'jungle-search-leaf-training-manifest-v1', 'splits': {'dev': dev_item}}
    for arm in ('O', 'L'):
        selected = component_weights([r for r in rows if r['split'] == 'train' and r['arm'] == arm])
        manifest['splits'][arm] = write_rows(root, prepared / (arm + '.jsonl'), [*old, *selected])
    write_json(prepared / 'manifest.json', manifest)
    write_json(prepared / 'decisions.json', decisions_from_rows(package, dev_all))
    confirm = selected_candidates(package, confirmation=True)
    write_json(prepared / 'confirmation-structure.json', {'schema': 'jungle-search-leaf-confirmation-structure-v1',
               'candidate_ids': [c['id'] for c in confirm], 'groups': sorted({package['split_plan']['assignments'][c['episode_id']]['group_id'] for c in confirm}),
               'teacher_scored': False, 'model_evaluated': False})
    audit = {'ready_for_training': True, 'old_train_rows': len(old), 'old_components': len(old_groups),
             'new_rows_per_arm': len(train_ids['O']), 'new_components': len(new_groups),
             'new_optimization_fraction': len(new_groups) / (len(old_groups) + len(new_groups)),
             'train_rows_per_arm': len(old) + len(train_ids['O']), 'dev_rows': len(dev), 'dev_components': len(dev_groups),
             'dev_arm_rows': dict(Counter(r['arm'] for r in dev)), 'confirmation_rows_unscored': len(confirm),
             'direct_teacher_calls': calls, 'unique_complete_requests': len(responses),
             'cross_arm_or_row_label_reuses': len(candidates) - len(responses), 'pilot': pilot_result,
             'independent_native_replay_audit': True, 'terminal_rows_excluded_from_optimization': len(dev_all) - len(dev),
             'confirmation_scored': False, 'prefix_audit_completions': completions}
    write_json(output / 'audit.json', audit); size_check()
    result = {**provenance(root, protocol), 'passed': True, **audit, 'elapsed_seconds': time.perf_counter() - start,
              'manifest': binding(root, prepared / 'manifest.json'), 'artifact_bytes': sum(p.stat().st_size for p in output.rglob('*') if p.is_file())}
    write_json(output / 'result.json', result)
    return result
