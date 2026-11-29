"""One bounded budget extension followed by portable, dev-verified exports."""
import gzip
import json
import platform
import statistics
import time

import numpy as np
import torch

from .data.development import sha256_file
from .data.supervision_study import committed_config, provenance, write_json
from .features import FEATURE_SCHEMA
from .holdout import assess
from .inference import CPUModel
from .model import SparseNetwork
from .piece_sharing import CHECKPOINT_SCHEMA, make_model, numpy_probabilities
from .supervision_training import train_trial
from .training import export_model, read_split


def export_selected(folder, spec, rows):
    checkpoint = torch.load(folder / 'selected.pt', map_location='cpu', weights_only=True)
    if checkpoint['schema'] != CHECKPOINT_SCHEMA or checkpoint['spec'] != spec:
        raise ValueError('unexpected selected model')
    model = make_model(spec)
    model.load_state_dict(checkpoint['state'])
    canonical = SparseNetwork(spec['hidden'], FEATURE_SCHEMA)
    mode = spec['input']
    if mode not in ('full', 'presence', 'presence_board'):
        raise ValueError('only the three fixed confirmation models can be exported')
    with torch.no_grad():
        table = model.core.pieces.weight
        if mode != 'full':
            table = table.repeat_interleave(63, dim=0)
        canonical.pieces.weight.copy_(table)
        canonical.context.weight.copy_(model.core.context.weight)
        if mode == 'presence_board':
            canonical.context.weight.zero_()
        canonical.hidden_bias.copy_(model.core.hidden_bias)
        canonical.output.load_state_dict(model.core.output.state_dict())
    export_model(folder / 'model.json', canonical, {
        'checkpoint_sha256': sha256_file(folder / 'selected.pt'), 'source_spec': spec,
        'scope': 'expanded F1 table for standard-library evaluation, not extra trainable parameters'})
    cpu = CPUModel.load(folder / 'model.json')
    probabilities = [cpu.predict(row) for row in rows]
    with gzip.open(folder / 'dev-selected.jsonl.gz', 'rt') as stream:
        expected = json.load(stream)['probabilities']
    if len(expected) != len(probabilities):
        raise ValueError('export row count mismatch')
    error = max(abs(a - b) for x, y in zip(probabilities, expected) for a, b in zip(x, y))
    if error > 1e-5:
        raise ValueError('portable export differs from selected development predictions')
    with gzip.open(folder / 'dev-cpu.jsonl.gz', 'wt') as stream:
        stream.write(json.dumps({'probabilities': probabilities}, separators=(',', ':')) + chr(10))
    return {'max_probability_error': error, 'dev_metrics': assess(rows, probabilities)[0],
            'scope': 'standard-library CPU forward on D only; no test reading'}


def run(root, protocol, dataset, output):
    started = time.perf_counter()
    config = committed_config(root, protocol)
    if config['experiment_id'] != 'feature-convergence-budget-v1' or config['allowed_splits'] != ['medium', 'dev']:
        raise ValueError('unknown budget protocol')
    if sha256_file(dataset / 'manifest.json') != config['dataset_manifest_sha256']:
        raise ValueError('dataset changed')
    manifest = json.loads((dataset / 'manifest.json').read_text())
    rows = {s: read_split(dataset / (s + '.jsonl'), manifest['splits'][s]) for s in ('medium', 'dev')}
    previous_path = root / config['previous_result']['path']
    if sha256_file(previous_path) != config['previous_result']['sha256']:
        raise ValueError('previous result changed')
    previous = json.loads(previous_path.read_text())
    for name in ('learning_rate', 'batch_size', 'threads', 'evaluation_batch_size'):
        if config['training'][name] != previous['protocol']['training'][name]:
            raise ValueError('extension changed training settings')
    old_steps = previous['protocol']['training']['checkpoints']
    if config['training']['checkpoints'][:len(old_steps)] != old_steps:
        raise ValueError('extension must preserve the complete old checkpoint prefix')
    output.mkdir(parents=True, exist_ok=False)
    run_provenance = provenance(root, protocol)
    run_provenance['dataset_manifest_sha256'] = config['dataset_manifest_sha256']
    for name in ('scripts/converge_features.py', 'scripts/verify_convergence.py'):
        run_provenance['code_sha256'][name] = sha256_file(root / name)
    write_json(output / 'provenance.json', run_provenance)
    torch.set_num_threads(config['training']['threads'])
    torch.use_deterministic_algorithms(True)
    trials = []
    for item in config['models']:
        for seed in config['seeds']:
            folder = output / f'medium-{item["id"]}-seed{seed}'
            result = train_trial({'train': rows['medium'], 'dev': rows['dev']}, item['spec'], seed,
                config['training'], folder, run_provenance, model_factory=make_model,
                numpy_forward=numpy_probabilities, checkpoint_schema=CHECKPOINT_SCHEMA)
            old = next(t for t in previous['trials'] if
                       (t['level'], t['model_id'], t['seed']) == ('medium', item['id'], seed))
            if result['initial_state_sha256'] != old['initial_state_sha256'] or result['history'][:len(old_steps)] != old['history']:
                raise ValueError('old 512-step prefix failed exact replay')
            result['prefix_replay_exact'] = True
            result['previous_selected_step'] = old['selected_step']
            result['previous_dev_metrics'] = old['final_metrics']['dev']
            result['portable_export'] = export_selected(folder, item['spec'], rows['dev'])
            for name in ('model.json', 'dev-cpu.jsonl.gz'):
                result['artifacts'][name] = {'bytes': (folder / name).stat().st_size, 'sha256': sha256_file(folder / name)}
            write_json(folder / 'result.json', result)
            result.update(model_id=item['id'], level='medium', directory=folder.name)
            trials.append(result)
            print(item['id'], seed, 'step', result['selected_step'], 'D CE',
                  round(result['final_metrics']['dev']['equal_group_cross_entropy'], 6), flush=True)
    for seed in config['seeds']:
        if len({t['minibatch_order_sha256'] for t in trials if t['seed'] == seed}) != 1:
            raise ValueError('models used different update orders')
    summaries = []
    for item in config['models']:
        chosen = [t for t in trials if t['model_id'] == item['id']]
        summaries.append({'model_id': item['id'], 'steps': [t['selected_step'] for t in chosen],
            'trainable_parameters': chosen[0]['trainable_parameter_count'],
            'dev': {k: statistics.mean(t['final_metrics']['dev'][k] for t in chosen) for k in
                    ('equal_group_cross_entropy', 'cross_entropy', 'accuracy', 'brier_sum_3_classes')},
            'last_train_group_ce': statistics.mean(t['history'][-1]['metrics']['train']['equal_group_cross_entropy'] for t in chosen),
            'last_dev_group_ce': statistics.mean(t['history'][-1]['metrics']['dev']['equal_group_cross_entropy'] for t in chosen)})
    final = {'protocol': config, 'provenance': run_provenance, 'trials': trials, 'summaries': summaries,
             'baselines': previous['baselines'], 'test_files_opened': False,
             'budget_edge_trials': [t['directory'] for t in trials if t['selected_step'] == max(config['training']['checkpoints'])],
             'elapsed_trial_seconds': sum(t['elapsed_seconds'] for t in trials),
             'elapsed_seconds_including_export': time.perf_counter() - started,
             'environment': {'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__}}
    write_json(output / 'result.json', final)
    return final
