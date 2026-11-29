"""Standard-library freeze gate and one reserved-C confirmation."""
from collections import Counter, defaultdict
import gzip
import json
import math
import platform
import random
import statistics
import time

from .data.development import sha256_file
from .data.pikafish_reserve import read_split
from .data.supervision_study import committed_config, provenance, write_json
from .holdout import assess
from .inference import CPUModel

MODEL_IDS = ('f1-h64', 'presence-h64', 'presence-board-h64')
SEEDS = (1729, 1730, 1731)


def paired(first, second, settings, indices):
    if not first or set(first) != set(second):
        raise ValueError('paired group identity differs')
    deltas = {g: first[g] - second[g] for g in sorted(first)}
    values = list(deltas.values())
    rng = random.Random(settings['seed'])
    samples = sorted(sum(rng.choices(values, k=len(values))) / len(values)
                     for _ in range(settings['resamples']))
    return {'mean_difference': statistics.mean(values), 'group_differences': deltas,
            'percentile_interval': [samples[i] for i in indices]}


def diagnostics(rows, probabilities):
    totals = defaultdict(float)
    sizes = Counter(r['group_id'] for r in rows)
    for row in rows:
        totals[row['group_id']] += row['weight']
    bins = {'class': defaultdict(lambda: [0., 0., 0]), 'group_rows': defaultdict(lambda: [0., 0., 0])}
    for row, p in zip(rows, probabilities):
        target = row['target_wld'].index(1)
        mass = row['weight'] / totals[row['group_id']] / len(totals)
        n = sizes[row['group_id']]
        keys = {'class': ('win', 'loss', 'draw')[target],
                'group_rows': '001-016' if n <= 16 else '017-064' if n <= 64 else '065+'}
        for axis, key in keys.items():
            cell = bins[axis][key]
            cell[0] += mass
            cell[1] -= mass * math.log(max(p[target], 1e-12))
            cell[2] += 1
    return {axis: {k: {'group_mass': v[0], 'group_weighted_ce': v[1] / v[0], 'rows': v[2]}
                   for k, v in cells.items()} for axis, cells in bins.items()}


def freeze(root, dataset, training, path):
    if path.exists():
        raise ValueError('preserve an existing frozen protocol')
    source = json.loads((training / 'result.json').read_text())
    verified = json.loads((training / 'verification.json').read_text())
    if (source['protocol']['experiment_id'] != 'feature-convergence-budget-v1' or source['test_files_opened'] or
            verified['result_sha256'] != sha256_file(training / 'result.json') or
            not verified['budget_sources_verified'] or verified['trials_checked'] != 9):
        raise ValueError('freeze requires a verified, development-only budget result')
    if sha256_file(dataset / 'manifest.json') != source['protocol']['dataset_manifest_sha256']:
        raise ValueError('dataset differs from budget study')
    manifest = json.loads((dataset / 'manifest.json').read_text())
    models = []
    for t in source['trials']:
        folder = training / t['directory']
        models.append({'model_id': t['model_id'], 'seed': t['seed'], 'directory': t['directory'],
                       'spec': t['spec'], 'selected_step': t['selected_step'],
                       'result_sha256': sha256_file(folder / 'result.json'),
                       'checkpoint_sha256': t['artifacts']['selected.pt']['sha256'],
                       'model_sha256': t['artifacts']['model.json']['sha256']})
    config = {'schema_version': 1, 'experiment_id': 'feature-convergence-confirmation-v1',
              'dataset_manifest_sha256': sha256_file(dataset / 'manifest.json'),
              'test_split': manifest['splits']['test'], 'models': models,
              'training_result_sha256': sha256_file(training / 'result.json'),
              'training_verification_sha256': sha256_file(training / 'verification.json'),
              'confirmation': source['protocol']['confirmation'], 'no_retraining': True}
    write_json(path, config)
    print('Wrote concrete freeze for nine weights; commit it before evaluating C.')
    return config


def verify_sources(root, dataset, training, protocol):
    config = committed_config(root, protocol)
    if config['experiment_id'] != 'feature-convergence-confirmation-v1' or config['no_retraining'] is not True:
        raise ValueError('unexpected confirmation protocol')
    if sha256_file(dataset / 'manifest.json') != config['dataset_manifest_sha256']:
        raise ValueError('dataset identity differs')
    manifest = json.loads((dataset / 'manifest.json').read_text())
    if (manifest['dataset_id'] != 'data-supervision-v1' or manifest['test_model_evaluated'] is not False or
            any(manifest['isolation']['overlap'].values()) or manifest['splits']['test'] != config['test_split'] or
            config['test_split']['path'] != 'test.jsonl'):
        raise ValueError('C identity/isolation differs from frozen preparation')
    if (sha256_file(training / 'result.json') != config['training_result_sha256'] or
            sha256_file(training / 'verification.json') != config['training_verification_sha256']):
        raise ValueError('training evidence changed')
    source = json.loads((training / 'result.json').read_text())
    verified = json.loads((training / 'verification.json').read_text())
    if (source['protocol']['experiment_id'] != 'feature-convergence-budget-v1' or source['test_files_opened'] or
            source['protocol']['dataset_manifest_sha256'] != config['dataset_manifest_sha256'] or
            verified['result_sha256'] != config['training_result_sha256'] or
            not verified['budget_sources_verified'] or verified['trials_checked'] != 9 or
            config['confirmation'] != source['protocol']['confirmation']):
        raise ValueError('confirmation differs from the pre-budget policy/evidence')
    expected = {(m, s) for m in MODEL_IDS for s in SEEDS}
    if len(config['models']) != 9 or {(m['model_id'], m['seed']) for m in config['models']} != expected:
        raise ValueError('frozen candidate/seed inventory differs')
    trials = {(t['model_id'], t['seed']): t for t in source['trials']}
    for item in config['models']:
        t = trials[item['model_id'], item['seed']]
        if (item['directory'] != f'medium-{item["model_id"]}-seed{item["seed"]}' or
                item['spec'] != t['spec'] or item['selected_step'] != t['selected_step'] or
                t['portable_export']['max_probability_error'] > 1e-5):
            raise ValueError('selected identity or export validation changed')
        folder = training / item['directory']
        for name, key in (('result.json', 'result_sha256'), ('selected.pt', 'checkpoint_sha256'), ('model.json', 'model_sha256')):
            if sha256_file(folder / name) != item[key]:
                raise ValueError('frozen file changed: ' + name)
        if (item['checkpoint_sha256'] != t['artifacts']['selected.pt']['sha256'] or
                item['model_sha256'] != t['artifacts']['model.json']['sha256']):
            raise ValueError('frozen weights do not match selected training artifacts')
        portable = json.loads((folder / 'model.json').read_text())
        if portable['provenance']['checkpoint_sha256'] != item['checkpoint_sha256'] or portable['provenance']['source_spec'] != item['spec']:
            raise ValueError('portable model origin differs')
        CPUModel(portable)
    return config, source


def evaluate(root, dataset, training, protocol, output):
    if output.exists():
        raise ValueError('preserve the existing first C evaluation, including partial evidence')
    start = time.perf_counter()
    config, source = verify_sources(root, dataset, training, protocol)
    # All code/protocol/weight gates complete before the first access to C.
    output.mkdir(parents=True, exist_ok=False)
    run_provenance = provenance(root, protocol)
    for name in ('scripts/converge_features.py', 'scripts/verify_convergence.py'):
        run_provenance['code_sha256'][name] = sha256_file(root / name)
    write_json(output / 'started.json', {'provenance': run_provenance, 'protocol': config})
    rows = read_split(dataset / 'test.jsonl', config['test_split'])
    if len({r['group_id'] for r in rows}) != config['test_split']['groups']:
        raise ValueError('C group count changed')
    trials = []
    for item in config['models']:
        cpu = CPUModel.load(training / item['directory'] / 'model.json')
        probabilities = [cpu.predict(row) for row in rows]
        metrics, groups = assess(rows, probabilities)
        path = output / (item['directory'] + '-C.jsonl.gz')
        with gzip.open(path, 'wt') as stream:
            for row, p in zip(rows, probabilities):
                stream.write(json.dumps({'source': row['source'], 'group_id': row['group_id'],
                    'target_wld': row['target_wld'], 'weight': row['weight'], 'probabilities': p},
                    separators=(',', ':'), allow_nan=False) + chr(10))
        trials.append({**item, 'metrics': metrics, 'group_ce': groups, 'diagnostics': diagnostics(rows, probabilities),
                       'prediction_file': path.name, 'prediction_sha256': sha256_file(path)})
        print(item['model_id'], item['seed'], 'C CE', round(metrics['equal_group_cross_entropy'], 6), flush=True)
    aggregate = {}
    group_means = {}
    for name in MODEL_IDS:
        selected = [t for t in trials if t['model_id'] == name]
        aggregate[name] = {'seed_mean': {k: statistics.mean(t['metrics'][k] for t in selected) for k in selected[0]['metrics']},
                           'seed_group_ce_sample_std': statistics.stdev(t['metrics']['equal_group_cross_entropy'] for t in selected)}
        group_means[name] = {g: statistics.mean(t['group_ce'][g] for t in selected) for g in selected[0]['group_ce']}
    policy = config['confirmation']
    comparisons = []
    for first, second in policy['primary_comparisons'] + policy['secondary_comparisons']:
        primary = [first, second] in policy['primary_comparisons']
        indices = policy['bootstrap']['family_indices'] if primary else policy['bootstrap']['descriptive_indices']
        detail = paired(group_means[first], group_means[second], policy['bootstrap'], indices)
        comparisons.append({'first': first, 'second': second, 'primary': primary,
            'interval_level': .975 if primary else .95,
            'seed_differences': [next(t['metrics']['equal_group_cross_entropy'] for t in trials if (t['model_id'], t['seed']) == (first, seed)) -
                                 next(t['metrics']['equal_group_cross_entropy'] for t in trials if (t['model_id'], t['seed']) == (second, seed)) for seed in SEEDS],
            **detail})
    priors = {'uniform': [1 / 3] * 3, **{'medium_' + k + '_prior': v['wld'] for k, v in source['baselines']['medium'].items()}}
    baselines = {k: {'wld': p, 'metrics': assess(rows, [p] * len(rows))[0]} for k, p in priors.items()}
    final = {'experiment_id': config['experiment_id'], 'protocol': config, 'provenance': run_provenance,
        'trials': trials, 'aggregate': aggregate, 'comparisons': comparisons, 'baselines': baselines,
        'both_presence_variants_support_improvement': all(c['percentile_interval'][1] < 0 for c in comparisons if c['primary']),
        'elapsed_seconds': time.perf_counter() - start, 'environment': {'python': platform.python_version(), 'platform': platform.platform()},
        'scope': 'first C model evaluation; frozen weights, two Bonferroni 97.5% percentile intervals; conditional on sampled source and fixed seeds; no retraining'}
    write_json(output / 'result.json', final)
    return final
