"""Committed, development-only material/position comparison."""

import gzip
import json
import platform
import statistics

import numpy as np
import torch

from .data.development import sha256_file
from .data.supervision_study import committed_config, provenance, write_json
from .piece_sharing import CHECKPOINT_SCHEMA, make_model, numpy_probabilities
from .supervision_training import train_trial
from .training import read_split


def load_development(dataset, expected_sha256):
    if sha256_file(dataset / 'manifest.json') != expected_sha256:
        raise ValueError('dataset manifest changed')
    manifest = json.loads((dataset / 'manifest.json').read_text())
    # Explicit allowlist: never iterate every entry of the manifest.
    return {s: read_split(dataset / (s + '.jsonl'), manifest['splits'][s])
            for s in ('small', 'medium', 'dev')}


def replay_checks(results, reference):
    checks = []
    fields = ('spec', 'selected_step', 'history', 'final_metrics',
              'initial_state_sha256', 'minibatch_order_sha256')
    for trial in results:
        previous = [r for r in reference['trials'] if (r['model_id'], r['level'], r['seed']) ==
                    (trial['model_id'], trial['level'], trial['seed'])]
        if not previous:
            continue
        if len(previous) != 1 or any(trial[k] != previous[0][k] for k in fields):
            raise ValueError('historical control failed exact replay: ' + trial['directory'])
        checks.append({'directory': trial['directory'], 'exact_fields': list(fields)})
    if len(checks) != 9:
        raise ValueError('expected six F1 and three Small presence replays')
    return checks


def initial_function_checks(results, output, seeds):
    checks = []
    for level in ('small', 'medium'):
        for seed in seeds:
            initial = {}
            for model_id in ('presence-h64', 'f1-tied-init-h64', 'factorized-h64'):
                trial = next(r for r in results if (r['level'], r['seed'], r['model_id']) ==
                             (level, seed, model_id))
                with gzip.open(output / trial['directory'] / 'dev-curve.jsonl.gz', 'rt') as stream:
                    first = json.loads(next(stream))
                if first['step'] != 0:
                    raise ValueError('missing initial checkpoint')
                initial[model_id] = np.asarray(first['probabilities'])
            error = max(float(np.max(np.abs(p - initial['presence-h64']))) for p in initial.values())
            if error != 0:
                raise ValueError('initial functions are not exactly matched')
            checks.append({'level': level, 'seed': seed, 'max_probability_error': error})
    return checks


def run(root, protocol, dataset, output):
    config = committed_config(root, protocol)
    if config['experiment_id'] != 'piece-sharing-v1' or config['allowed_splits'] != ['small', 'medium', 'dev']:
        raise ValueError('unknown development protocol')
    rows = load_development(dataset, config['dataset_manifest_sha256'])
    reference_path = root / config['reference_result']['path']
    if sha256_file(reference_path) != config['reference_result']['sha256']:
        raise ValueError('historical result changed')
    reference = json.loads(reference_path.read_text())
    if (reference['protocol']['training'] != config['training'] or
            reference['protocol']['dataset_manifest_sha256'] != config['dataset_manifest_sha256']):
        raise ValueError('historical controls use a different training/data protocol')
    output.mkdir(parents=True, exist_ok=False)
    run_provenance = provenance(root, protocol)
    for name in ('scripts/run_piece_sharing.py', 'scripts/verify_piece_sharing.py',
                 'scripts/verify_supervision_results.py'):
        run_provenance['code_sha256'][name] = sha256_file(root / name)
    run_provenance.update(dataset_manifest_sha256=config['dataset_manifest_sha256'],
                          reference_result_sha256=config['reference_result']['sha256'])
    write_json(output / 'provenance.json', run_provenance)
    torch.set_num_threads(config['training']['threads'])
    torch.use_deterministic_algorithms(True)
    results = []
    for item in config['models']:
        for level in ('small', 'medium'):
            for seed in config['seeds']:
                folder = output / f'{level}-{item["id"]}-seed{seed}'
                result = train_trial({'train': rows[level], 'dev': rows['dev']}, item['spec'], seed,
                    config['training'], folder, run_provenance, model_factory=make_model,
                    numpy_forward=numpy_probabilities, checkpoint_schema=CHECKPOINT_SCHEMA)
                result.update(model_id=item['id'], level=level, directory=folder.name)
                results.append(result)
                print(level, item['id'], seed, 'step', result['selected_step'], 'dev CE',
                      round(result['final_metrics']['dev']['equal_group_cross_entropy'], 6), flush=True)
    for seed in config['seeds']:
        for level in ('small', 'medium'):
            if len({r['minibatch_order_sha256'] for r in results if r['seed'] == seed and r['level'] == level}) != 1:
                raise ValueError('different minibatch orders')
        for item in config['models']:
            if len({r['initial_state_sha256'] for r in results if r['seed'] == seed and r['model_id'] == item['id']}) != 1:
                raise ValueError('different cross-scale initial weights')
    summaries = []
    for item in config['models']:
        for level in ('small', 'medium'):
            trials = [r for r in results if r['model_id'] == item['id'] and r['level'] == level]
            summaries.append({'model_id': item['id'], 'level': level,
                'steps': [r['selected_step'] for r in trials],
                'trainable_parameters': trials[0]['trainable_parameter_count'],
                'train_group_ce': statistics.mean(r['final_metrics']['train']['equal_group_cross_entropy'] for r in trials),
                'dev': {k: statistics.mean(r['final_metrics']['dev'][k] for r in trials) for k in
                        ('equal_group_cross_entropy', 'cross_entropy', 'accuracy', 'brier_sum_3_classes')}})
    final = {'protocol': config, 'provenance': run_provenance, 'summaries': summaries, 'trials': results,
             'baselines': reference['baselines'], 'historical_replays': replay_checks(results, reference),
             'matched_initial_functions': initial_function_checks(results, output, config['seeds']),
             'test_files_opened': False, 'elapsed_trial_seconds': sum(r['elapsed_seconds'] for r in results),
             'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                             'numpy': np.__version__, 'platform': platform.platform()}}
    write_json(output / 'result.json', final)
    return final
