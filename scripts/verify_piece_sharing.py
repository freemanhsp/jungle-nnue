#!/usr/bin/env python3
"""Audit saved probabilities, initial matching, controls, and predeclared dev slices."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

from verify_supervision_results import sha, verify

ROOT = Path(__file__).resolve().parents[1]


def slices(rows):
    sizes = Counter(r['group_id'] for r in rows)
    totals = defaultdict(float)
    for row in rows:
        totals[row['group_id']] += row['weight']
    mass = [r['weight'] / totals[r['group_id']] / len(totals) for r in rows]
    axes = {k: defaultdict(list) for k in ('pieces', 'count_balance', 'turn_index', 'group_rows', 'period')}
    for i, row in enumerate(rows):
        own = sum(p > 0 for p in row['board'])
        other = sum(p < 0 for p in row['board'])
        count = own + other
        turn = row['source']['turn_index']
        length = sizes[row['group_id']]
        keys = {'pieces': '01-08' if count <= 8 else '09-12' if count <= 12 else '13-16',
                'count_balance': 'own_more' if own > other else 'own_fewer' if own < other else 'equal',
                'turn_index': '000-063' if turn < 64 else '064-127' if turn < 128 else '128+',
                'group_rows': '001-016' if length <= 16 else '017-064' if length <= 64 else '065+',
                'period': str(row['source']['training_step'])}
        for axis, key in keys.items():
            axes[axis][key].append(i)
    return mass, axes


def check_and_analyze(run, dataset, output):
    result = json.loads((run / 'result.json').read_text())
    config = result['protocol']
    report = verify(run, dataset, output, pairs=config['comparisons'], quiet=True)
    head = result['provenance']['git_head']
    protocol_bytes = subprocess.check_output(['git', 'show', head + ':configs/experiments/piece-sharing-v1.json'], cwd=ROOT)
    if json.loads(protocol_bytes) != config or result['provenance']['git_dirty']:
        raise ValueError('run protocol is not from a clean committed version')
    if hashlib.sha256(protocol_bytes).hexdigest() != result['provenance']['protocol_sha256']:
        raise ValueError('protocol byte identity mismatch')
    for name, expected_sha in result['provenance']['code_sha256'].items():
        recorded = subprocess.check_output(['git', 'show', head + ':' + name], cwd=ROOT)
        if hashlib.sha256(recorded).hexdigest() != expected_sha:
            raise ValueError('source differs from recorded Git version')
    expected = {(level, item['id'], seed) for item in config['models']
                for level in ('small', 'medium') for seed in config['seeds']}
    trials = {(r['level'], r['model_id'], r['seed']): r for r in result['trials']}
    if set(trials) != expected or len(result['trials']) != len(expected):
        raise ValueError('trial set differs from protocol')
    reference_path = ROOT / config['reference_result']['path']
    if sha(reference_path) != config['reference_result']['sha256']:
        raise ValueError('reference identity changed')
    reference = json.loads(reference_path.read_text())
    replay_count = 0
    for key, trial in trials.items():
        model = next(m for m in config['models'] if m['id'] == key[1])
        if trial['spec'] != model['spec'] or len(trial['history']) != len(config['training']['checkpoints']):
            raise ValueError('trial specification/curve mismatch')
        if trial != {**json.loads((run / trial['directory'] / 'result.json').read_text()),
                      'model_id': key[1], 'level': key[0], 'directory': trial['directory']}:
            raise ValueError('aggregate trial differs from on-disk result')
        previous = [r for r in reference['trials'] if (r['level'], r['model_id'], r['seed']) == key]
        if previous:
            for field in ('spec', 'history', 'final_metrics', 'selected_step', 'initial_state_sha256', 'minibatch_order_sha256'):
                if trial[field] != previous[0][field]:
                    raise ValueError('historical replay changed')
            replay_count += 1
    if replay_count != 9:
        raise ValueError('missing historical replays')
    initial_checks = 0
    for seed in config['seeds']:
        for level in ('small', 'medium'):
            current = [trials[level, item['id'], seed] for item in config['models']]
            if len({r['minibatch_order_sha256'] for r in current}) != 1:
                raise ValueError('minibatch order mismatch')
            initials = []
            for model in ('presence-h64', 'f1-tied-init-h64', 'factorized-h64'):
                with gzip.open(run / trials[level, model, seed]['directory'] / 'dev-curve.jsonl.gz', 'rt') as stream:
                    initials.append(json.loads(next(stream))['probabilities'])
            if not all(p == initials[0] for p in initials):
                raise ValueError('initial function mismatch')
            initial_checks += 1
        for model in config['models']:
            if trials['small', model['id'], seed]['initial_state_sha256'] != trials['medium', model['id'], seed]['initial_state_sha256']:
                raise ValueError('cross-scale initial weights differ')
    for summary in result['summaries']:
        selected = [trials[summary['level'], summary['model_id'], seed] for seed in config['seeds']]
        for metric, value in summary['dev'].items():
            if value != statistics.mean(t['final_metrics']['dev'][metric] for t in selected):
                raise ValueError('summary metric mismatch')
    rows = [json.loads(line) for line in (dataset / 'dev.jsonl').read_text().splitlines()]
    mass, axes = slices(rows)
    grouped = {}
    for level in ('small', 'medium'):
        for item in config['models']:
            losses = []
            for seed in config['seeds']:
                trial = trials[level, item['id'], seed]
                with gzip.open(run / trial['directory'] / 'dev-selected.jsonl.gz', 'rt') as stream:
                    p = json.load(stream)['probabilities']
                losses.append([-math.log(max(v[r['target_wld'].index(1)], 1e-12)) for r, v in zip(rows, p)])
            loss = [statistics.mean(v) for v in zip(*losses)]
            grouped[level + '/' + item['id']] = {
                axis: {key: {'rows': len(indices), 'groups': len({rows[i]['group_id'] for i in indices}),
                             'group_mass': sum(mass[i] for i in indices),
                             'group_weighted_ce': sum(mass[i] * loss[i] for i in indices) / sum(mass[i] for i in indices),
                             'group_wld': [sum(mass[i] * rows[i]['target_wld'][k] for i in indices) / sum(mass[i] for i in indices)
                                           for k in range(3)]}
                       for key, indices in sorted(cells.items())}
                for axis, cells in axes.items()}
            for cells in grouped[level + '/' + item['id']].values():
                combined = sum(c['group_mass'] * c['group_weighted_ce'] for c in cells.values())
                expected_ce = statistics.mean(trials[level, item['id'], s]['final_metrics']['dev']['equal_group_cross_entropy']
                                              for s in config['seeds'])
                if abs(combined - expected_ce) > 1e-7:
                    raise ValueError('slice contributions do not sum to the primary metric')
    report.update(historical_exact_replays=replay_count, matched_initial_function_groups=initial_checks,
                  dev_slices=grouped, slice_scope='seed-average loss; original group weights restricted to slice and renormalized; groups can cross slices',
                  provenance_verified=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print({k: report[k] for k in ('trials_checked', 'probability_vectors_checked', 'max_metric_difference',
                                'historical_exact_replays', 'matched_initial_function_groups')})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check_and_analyze(args.run, args.dataset, args.output)
