"""Independently verify saved capacity-comparison outputs, without inference."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from jungle_nnue.capacity_restart_training import initialize


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def metrics(rows, p):
    """Aggregate row-weighted losses within components, then equally across them."""
    q = np.asarray([r['target_wld'] for r in rows], dtype=np.float64)
    weights = np.asarray([r['weight'] for r in rows], dtype=np.float64)
    if (p.shape != q.shape or not np.isfinite(p).all() or not np.isfinite(q).all()
            or (p < 0).any() or (p > 1).any() or (q < 0).any() or (q > 1).any()
            or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)
            or not np.allclose(q.sum(1), 1, atol=1e-6, rtol=0)
            or not np.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError('invalid prediction, target or weight')
    groups = list(dict.fromkeys(r['group_id'] for r in rows))
    index = {g: i for i, g in enumerate(groups)}
    ids = np.asarray([index[r['group_id']] for r in rows])
    denominator = np.bincount(ids, weights=weights)
    ce = -(q * np.log(np.maximum(p, 1e-12))).sum(1)
    entropy = -(q * np.log(np.maximum(q, 1e-12))).sum(1)
    mse = ((p[:, 0] - p[:, 1]) - (q[:, 0] - q[:, 1])) ** 2
    values = {'teacher_cross_entropy': ce, 'teacher_entropy': entropy,
              'teacher_kl': ce - entropy, 'utility_mse': mse}
    by_group = {k: np.bincount(ids, weights=weights * v) / denominator
                for k, v in values.items()}
    return {**{k: float(v.mean()) for k, v in by_group.items()},
            'rows': len(rows), 'components': len(groups),
            'per_component': {g: {k: float(v[i]) for k, v in by_group.items()}
                              for i, g in enumerate(groups)}}


def decisions_metrics(rows, p, decisions, same_inventory=False):
    by_id = {r['id']: i for i, r in enumerate(rows)}
    groups = defaultdict(list)
    for decision in decisions:
        children = decision['children']
        if (not decision['all_children_nonterminal'] or decision['gap'] < .05
                or not all(c in by_id for c in children)):
            continue
        indices = [by_id[c] for c in children]
        if same_inventory:
            inventories = {tuple(sorted(v for v in rows[i]['position']['board'] if v))
                           for i in indices}
            if len(inventories) != 1:
                continue
        # Child probabilities use the opponent perspective of this parent.
        utility = p[indices, 1] - p[indices, 0]
        tied = utility.max() - utility <= 1e-8
        truth = np.asarray(decision['parent_utilities'])
        groups[decision['group_id']].append([
            float(truth.max() - truth[tied].mean()),
            float(np.mean(truth.max() - truth[tied] <= .01)),
            float(tied.sum() > 1)])
    result = {'decision_groups': sum(len(v) for v in groups.values()),
              'components': len(groups), 'per_component': {}}
    if groups:
        names = ('teacher_utility_regret', 'top_choice_accuracy', 'prediction_tie_fraction')
        components = {g: np.asarray(v).mean(0) for g, v in groups.items()}
        result.update(zip(names, np.asarray(list(components.values())).mean(0).tolist()))
        result['per_component'] = {g: dict(zip(names, v.tolist())) for g, v in components.items()}
    return result


def scores(rows, p, decisions):
    result = {'metrics': metrics(rows, p),
              'decisions': decisions_metrics(rows, p, decisions),
              'same_inventory_decisions': decisions_metrics(rows, p, decisions, True),
              'strata': {}}
    arms = []
    for row in rows:
        arm = None
        for field in ('sample_arm', 'arm', 'sample_kind'):
            if row.get(field) in ('O', 'ordinary'):
                arm = 'O'; break
            if row.get(field) in ('L', 'leaf', 'search-leaf'):
                arm = 'L'; break
        arms.append(arm)
    for arm in ('O', 'L'):
        indices = [i for i, value in enumerate(arms) if value == arm]
        if indices:
            result['strata'][arm] = metrics([rows[i] for i in indices], p[indices])
    return result


def compare(actual, expected, *, compact=False, trail='result', tolerance=1e-10):
    """Check the complete reported metric structure, not just displayed averages."""
    if isinstance(expected, dict):
        keys = set(actual) - ({'per_component'} if compact else set())
        if keys != set(expected):
            raise ValueError('metric keys differ: ' + trail)
        return max((compare(actual[k], v, compact=compact, trail=trail + '/' + k, tolerance=tolerance)
                    for k, v in expected.items()), default=0.)
    if isinstance(expected, (int, float)):
        if not np.isfinite(actual) or not np.isfinite(expected):
            raise ValueError('nonfinite metric: ' + trail)
        difference = abs(float(actual) - float(expected))
        if difference > tolerance:
            raise ValueError(f'metric differs: {trail}: {actual} != {expected}')
        return difference
    if actual != expected:
        raise ValueError('value differs: ' + trail)
    return 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default='configs/experiments/capacity-restart-v1.json')
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path.cwd(); protocol = root / args.protocol
    started = time.perf_counter(); deadline = started + 900
    torch.set_num_threads(2)
    cfg = json.loads(protocol.read_text()); folder = root / cfg['output']
    result_path = folder / 'result.json'; result = json.loads(result_path.read_text())
    protocol_hash = sha256(protocol)
    if (result['schema'] != 'jungle-capacity-restart-training-result-v1'
            or result['protocol_sha256'] != protocol_hash or result['git_dirty']
            or result['confirmation_opened'] or result['new_teacher_calls']):
        raise ValueError('training result identity differs')
    checked_hashes = 0

    def bound(path, expected):
        nonlocal checked_hashes
        if time.perf_counter() >= deadline:
            raise TimeoutError('saved verification exceeded 900 seconds')
        if sha256(root / path) != expected:
            raise ValueError('bound file changed: ' + str(path))
        checked_hashes += 1

    for path, digest in result['code_sha256'].items():
        bound(path, digest)
    # Hash all contract files, but decode only the three allowed data domains.
    for item in (*cfg['inputs'].values(), *cfg['reuse'].values()):
        bound(item['path'], item['sha256'])
    rows = {}
    for name in ('natural', 'dev', 'r10000'):
        item = cfg['inputs'][name]
        rows[name] = [json.loads(line) for line in (root / item['path']).read_text().splitlines()]
        if len(rows[name]) != item['rows'] or len({r['id'] for r in rows[name]}) != len(rows[name]):
            raise ValueError('data membership differs: ' + name)
    decisions = json.loads((root / cfg['inputs']['decisions']['path']).read_text())
    expected_inventory = {(a, c, s) for a in cfg['architectures']
                          for c in cfg['conditions'] for s in cfg['seeds']}
    actual_inventory = [(t['architecture'], t['data_condition'], t['seed']) for t in result['trials']]
    if len(actual_inventory) != 24 or len(set(actual_inventory)) != 24 or set(actual_inventory) != expected_inventory:
        raise ValueError('24-trial inventory differs')
    if result['reused_trials'] != 6 or result['optimization_steps_this_run'] != 18 * 6144:
        raise ValueError('training budget accounting differs')
    maximum = 0.; checked = 0; records = []; restored = []; independently_selected = {}
    old_hash = cfg['reuse']['protocol']['sha256']
    expected_parameters = {'F1-H64': 65859, 'F1-H512': 526851, 'P-H128': 136291, 'PT-H128': 3742819}
    for trial in result['trials']:
        directory = (root / trial['path']).parent
        expected_spec = cfg['architectures'][trial['architecture']]
        reused = trial['architecture'] == 'F1-H64'
        if trial['reused'] != reused or trial['spec'] != expected_spec:
            raise ValueError('trial architecture or reuse identity differs')
        if trial['condition'] != trial['architecture'] + '-' + trial['data_condition']:
            raise ValueError('trial condition identity differs')
        for key, digest in (('path', 'sha256'), ('checkpoint_path', 'checkpoint_sha256'), ('curve_path', 'curve_sha256')):
            bound(trial[key], trial[digest])
        for name, digest in trial.get('files_sha256', {}).items():
            bound(directory / name, digest)
        cp = torch.load(root / trial['checkpoint_path'], map_location='cpu', weights_only=True)
        expected_schema = 'jungle-restart-checkpoint-v1' if reused else 'jungle-capacity-restart-checkpoint-v1'
        expected_hash = old_hash if reused else protocol_hash
        if (cp['schema'] != expected_schema or cp['protocol_sha256'] != expected_hash
                or cp['seed'] != trial['seed'] or cp['step'] != trial['selected_step']
                or cp['condition'] != (trial['data_condition'] if reused else trial['condition'])
                or cp['spec'] != ({'kind': 'f1'} if reused else expected_spec)):
            raise ValueError('checkpoint identity differs')
        model = initialize(expected_spec, trial['seed'])
        if state_digest(model) != trial['initial_sha256']:
            raise ValueError('initial state identity differs')
        model.load_state_dict(cp['model'], strict=True)
        count = sum(p.numel() for p in model.parameters())
        if (state_digest(model) != trial['selected_sha256']
                or count != trial['parameters'] or count != expected_parameters[trial['architecture']]):
            raise ValueError('checkpoint restoration or parameter count differs')
        restored.append({'condition': trial['condition'], 'seed': trial['seed'],
                         'step': cp['step'], 'parameters': count, 'restored_sha256': state_digest(model)})
        del cp, model
        domains = {'natural': 'natural', 'dev': 'dev'}
        if trial['data_condition'] == 'R10':
            domains['restart'] = 'r10000'
        curve = json.loads((root / trial['curve_path']).read_text())
        if [p['step'] for p in curve] != cfg['checkpoints']:
            raise ValueError('checkpoint curve inventory differs')
        best = None

        def saved(domain, path):
            nonlocal checked
            if time.perf_counter() >= deadline:
                raise TimeoutError('saved verification exceeded 900 seconds')
            with gzip.open(path, 'rt') as stream:
                document = json.load(stream)
            rs = rows[domains[domain]]
            if document['ids'] != [r['id'] for r in rs]:
                raise ValueError('prediction identity differs: ' + str(path))
            checked += 1
            return scores(rs, np.asarray(document['probabilities'], dtype=np.float64), decisions)

        for point in curve:
            recomputed = {}
            for domain in domains:
                actual = saved(domain, directory / f"step{point['step']}-{domain}.json.gz")
                maximum = max(maximum, compare(actual, point['scores'][domain], compact=True))
                recomputed[domain] = actual
                m = actual['metrics']
                records.append({'architecture': trial['architecture'], 'condition': trial['data_condition'],
                                'seed': trial['seed'], 'reused': reused, 'step': point['step'], 'domain': domain,
                                **{k: v for k, v in m.items() if k != 'per_component'}})
            kl = recomputed['natural']['metrics']['teacher_kl']
            objective = (.75 * kl + .25 * recomputed['restart']['metrics']['teacher_kl']) if 'restart' in domains else kl
            maximum = max(maximum, compare(objective, point['train_objective_kl']))
            dev_kl = recomputed['dev']['metrics']['teacher_kl']
            if best is None or dev_kl < best[1]:
                best = (point['step'], dev_kl)
        if best[0] != trial['selected_step']:
            raise ValueError('earliest strict dev minimum differs')
        selected = {}
        for domain in domains:
            selected[domain] = saved(domain, directory / (domain + '-predictions.json.gz'))
            maximum = max(maximum, compare(selected[domain], trial['scores'][domain]))
        independently_selected[(trial['condition'], trial['seed'])] = selected

    for condition, stored in result['summary'].items():
        trials = [t for t in result['trials'] if t['condition'] == condition]
        actual = {'parameters': expected_parameters[trials[0]['architecture']],
                  'selected_steps': [t['selected_step'] for t in trials], 'seeds': [t['seed'] for t in trials]}
        selected = [independently_selected[(condition, t['seed'])] for t in trials]
        for domain in selected[0]:
            actual[domain] = {k: float(np.mean([s[domain]['metrics'][k] for s in selected]))
                              for k in ('teacher_kl', 'teacher_cross_entropy', 'utility_mse')}
        for key in ('decisions', 'same_inventory_decisions'):
            actual[key] = {k: float(np.mean([s['dev'][key][k] for s in selected]))
                           for k in ('teacher_utility_regret', 'top_choice_accuracy', 'decision_groups', 'components')
                           if k in selected[0]['dev'][key]}
        maximum = max(maximum, compare(actual, stored))
    if set(result['summary']) != {t['condition'] for t in result['trials']}:
        raise ValueError('summary inventory differs')
    output = root / 'artifacts/runs/capacity-restart/v1/analysis'
    output.mkdir(parents=True, exist_ok=True)
    curve_path = output / 'learning-curves.csv'
    with curve_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    report = {'schema': 'jungle-capacity-restart-saved-verification-v1', 'record_date': '2026-12-04',
              'training_result_sha256': sha256(result_path), 'protocol_sha256': protocol_hash,
              'verifier_sha256': sha256(Path(__file__)), 'passed': True,
              'files_hashed': checked_hashes, 'prediction_files_recomputed': checked,
              'maximum_metric_difference': maximum, 'checkpoints_restored': restored,
              'learning_curves_sha256': sha256(curve_path), 'learning_curve_rows': len(records),
              'confirmation_opened': False, 'new_inference_calls': 0, 'new_training_steps': 0,
              'elapsed_seconds': time.perf_counter() - started}
    (output / 'verification.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'checkpoints_restored'}, indent=2))


if __name__ == '__main__':
    main()
