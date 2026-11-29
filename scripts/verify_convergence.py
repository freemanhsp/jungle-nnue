#!/usr/bin/env python3
"""Independent saved-probability verification for budget and first-C results."""
from collections import defaultdict
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess

from verify_supervision_results import score, sha, verify

ROOT = Path(__file__).resolve().parents[1]


def check_provenance(result, protocol_name):
    p = result['provenance']
    raw = subprocess.check_output(['git', 'show', p['git_head'] + ':' + protocol_name], cwd=ROOT)
    if p['git_dirty'] or json.loads(raw) != result['protocol'] or hashlib.sha256(raw).hexdigest() != p['protocol_sha256']:
        raise ValueError('protocol is not the recorded committed version')
    for name, digest in p['code_sha256'].items():
        raw = subprocess.check_output(['git', 'show', p['git_head'] + ':' + name], cwd=ROOT)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('source differs from recorded commit')


def budget(run, dataset, output):
    result = json.loads((run / 'result.json').read_text())
    config = result['protocol']
    pairs = [(('medium', m), ('medium', 'f1-h64')) for m in ('presence-h64', 'presence-board-h64')]
    pairs.append((('medium', 'presence-board-h64'), ('medium', 'presence-h64')))
    report = verify(run, dataset, output, pairs=pairs, quiet=True, splits=('medium', 'dev'))
    check_provenance(result, 'configs/experiments/feature-convergence-budget-v1.json')
    prior = ROOT / config['previous_result']['path']
    if sha(prior) != config['previous_result']['sha256']:
        raise ValueError('old reference differs')
    old = json.loads(prior.read_text())
    rows = [json.loads(line) for line in (dataset / 'dev.jsonl').read_text().splitlines()]
    expected = {(m['id'], s) for m in config['models'] for s in config['seeds']}
    if len(result['trials']) != 9 or {(t['model_id'], t['seed']) for t in result['trials']} != expected:
        raise ValueError('budget trial inventory differs')
    portable_error = portable_metric_error = 0.
    for t in result['trials']:
        folder = run / t['directory']
        if t != {**json.loads((folder / 'result.json').read_text()), 'model_id': t['model_id'],
                 'level': 'medium', 'directory': t['directory']}:
            raise ValueError('trial aggregation differs')
        previous = next(r for r in old['trials'] if (r['level'], r['model_id'], r['seed']) == ('medium', t['model_id'], t['seed']))
        if t['history'][:len(previous['history'])] != previous['history'] or t['initial_state_sha256'] != previous['initial_state_sha256']:
            raise ValueError('old trajectory prefix differs')
        with gzip.open(folder / 'dev-cpu.jsonl.gz', 'rt') as stream:
            cpu = json.load(stream)['probabilities']
        with gzip.open(folder / 'dev-selected.jsonl.gz', 'rt') as stream:
            torch = json.load(stream)['probabilities']
        error = max(abs(a - b) for x, y in zip(cpu, torch) for a, b in zip(x, y))
        portable_error = max(portable_error, error)
        if error != t['portable_export']['max_probability_error']:
            raise ValueError('export error summary differs')
        actual, _ = score(rows, cpu)
        portable_metric_error = max(portable_metric_error, max(abs(v - t['portable_export']['dev_metrics'][k]) for k, v in actual.items()))
        portable = json.loads((folder / 'model.json').read_text())
        if portable['provenance']['checkpoint_sha256'] != t['artifacts']['selected.pt']['sha256'] or portable['provenance']['source_spec'] != t['spec']:
            raise ValueError('portable origin changed')
    if portable_error > 1e-5 or portable_metric_error > 1e-7:
        raise ValueError('portable export validation differs')
    for seed in config['seeds']:
        if len({t['minibatch_order_sha256'] for t in result['trials'] if t['seed'] == seed}) != 1:
            raise ValueError('batch ordering differs')
    report.update(budget_sources_verified=True, exact_prefix_replays=9,
                  portable_probability_max_error=portable_error, portable_metric_max_error=portable_metric_error,
                  portable_probability_vectors_checked=len(rows) * 9)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + chr(10))
    print({k: report[k] for k in ('trials_checked', 'probability_vectors_checked', 'max_metric_difference', 'exact_prefix_replays', 'portable_probability_max_error')})
    return report


def confirmation(run, dataset, training, output):
    result = json.loads((run / 'result.json').read_text())
    config = result['protocol']
    check_provenance(result, 'configs/experiments/feature-convergence-confirmation-v1.json')
    if sha(dataset / 'manifest.json') != config['dataset_manifest_sha256'] or sha(dataset / 'test.jsonl') != config['test_split']['sha256']:
        raise ValueError('C data identity differs')
    if sha(training / 'result.json') != config['training_result_sha256'] or sha(training / 'verification.json') != config['training_verification_sha256']:
        raise ValueError('training evidence differs')
    source = json.loads((training / 'result.json').read_text())
    if config['confirmation'] != source['protocol']['confirmation']:
        raise ValueError('confirmation rules changed after budget study')
    rows = [json.loads(line) for line in (dataset / 'test.jsonl').read_text().splitlines()]
    expected = {(m['model_id'], m['seed']): m for m in config['models']}
    trials = {(t['model_id'], t['seed']): t for t in result['trials']}
    if len(trials) != 9 or len(result['trials']) != 9 or set(trials) != set(expected):
        raise ValueError('confirmed candidate inventory differs')
    groups = {}
    max_error = 0.
    for key, trial in trials.items():
        for name, value in expected[key].items():
            if trial[name] != value:
                raise ValueError('trial does not match frozen weights')
        folder = training / trial['directory']
        for name, field in (('model.json', 'model_sha256'), ('selected.pt', 'checkpoint_sha256'), ('result.json', 'result_sha256')):
            if sha(folder / name) != trial[field]:
                raise ValueError('frozen artifact differs')
        path = run / trial['prediction_file']
        if sha(path) != trial['prediction_sha256']:
            raise ValueError('saved predictions differ')
        with gzip.open(path, 'rt') as stream:
            predictions = [json.loads(line) for line in stream]
        if len(predictions) != len(rows):
            raise ValueError('prediction row count differs')
        for row, p in zip(rows, predictions):
            if any(row[k] != p[k] for k in ('source', 'group_id', 'target_wld', 'weight')):
                raise ValueError('prediction identities differ')
        actual, grouped = score(rows, [p['probabilities'] for p in predictions])
        max_error = max(max_error, max(abs(v - trial['metrics'][k]) for k, v in actual.items()),
                        max(abs(v - trial['group_ce'][g]) for g, v in grouped.items()))
        groups[key] = grouped
    for name, aggregate in result['aggregate'].items():
        for metric, value in aggregate['seed_mean'].items():
            max_error = max(max_error, abs(value - statistics.mean(t['metrics'][metric] for (m, s), t in trials.items() if m == name)))
    policy = config['confirmation']
    expected_pairs = policy['primary_comparisons'] + policy['secondary_comparisons']
    if [[c['first'], c['second']] for c in result['comparisons']] != expected_pairs:
        raise ValueError('comparison family differs')
    for comparison in result['comparisons']:
        a, b = comparison['first'], comparison['second']
        primary = [a, b] in policy['primary_comparisons']
        if comparison['primary'] != primary or comparison['interval_level'] != (.975 if primary else .95):
            raise ValueError('comparison interval level differs')
        differences = {g: statistics.mean(groups[a, s][g] - groups[b, s][g] for s in (1729, 1730, 1731))
                       for g in sorted(groups[a, 1729])}
        values = list(differences.values())
        rng = random.Random(policy['bootstrap']['seed'])
        samples = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(policy['bootstrap']['resamples']))
        indices = policy['bootstrap']['family_indices'] if primary else policy['bootstrap']['descriptive_indices']
        max_error = max(max_error, abs(statistics.mean(values) - comparison['mean_difference']),
                        max(abs(samples[i] - v) for i, v in zip(indices, comparison['percentile_interval'])))
    priors = {'uniform': [1 / 3] * 3, **{'medium_' + k + '_prior': v['wld'] for k, v in source['baselines']['medium'].items()}}
    for name, baseline in result['baselines'].items():
        if priors[name] != baseline['wld']:
            raise ValueError('constant was not fixed from training')
        actual, _ = score(rows, [baseline['wld']] * len(rows))
        max_error = max(max_error, max(abs(v - baseline['metrics'][k]) for k, v in actual.items()))
    decision = all(c['percentile_interval'][1] < 0 for c in result['comparisons'] if c['primary'])
    if decision != result['both_presence_variants_support_improvement'] or max_error > 1e-7:
        raise ValueError('confirmation metric or decision differs')
    report = {'result_sha256': sha(run / 'result.json'), 'dataset_manifest_sha256': sha(dataset / 'manifest.json'),
              'test_sha256': sha(dataset / 'test.jsonl'), 'trials_checked': 9, 'probability_vectors_checked': len(rows) * 9,
              'max_metric_difference': max_error, 'primary_family_recomputed': True,
              'scope': 'saved C predictions and hashes only; no model inference/retraining'}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + chr(10))
    print(report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('budget', 'confirmation'))
    parser.add_argument('run', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--training', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'budget':
        budget(args.run, args.dataset, args.output)
    else:
        if args.training is None:
            parser.error('confirmation requires --training')
        confirmation(args.run, args.dataset, args.training, args.output)
