"""Frozen CUDA 10k/100k scale study using the existing four architectures."""

import copy
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .capacity_restart_training import ARCHITECTURES, initialize, align_padding, exposure
from .data.development import sha256_file
from .data.supervision_study import committed_config, provenance
from .engine.teacher import write_json
from .leaf_transfer_training import (_tensors, probabilities, measure, _save_predictions,
    _export, _portable, _portable_indices)
from .method_transfer import bindings, decision_sets
from .restart_training import compact, fit, sample_schedule
from .supervision_training import digest_state

CHECKPOINTS = [0, 96, 192, 384, 768, 1152, 1536, 2304, 3072, 4608, 6144,
               9216, 12288, 18432, 24576]
ROW_FIELDS = ('schema', 'dataset_schema', 'id', 'episode_id', 'group_id', 'position',
              'board', 'common_globals', 'history', 'rules', 'split', 'target_wld',
              'weight', 'sample_kind', 'sample_arm', 'arm')


def slim_rows(root, item):
    """Decode only train/dev observations; source import is separately SHA-bound."""
    path = Path(root) / item['path']
    if sha256_file(path) != item['sha256'] or path.stat().st_size != item['bytes']:
        raise ValueError('row file binding differs')
    result = []
    with path.open() as stream:
        for line in stream:
            value = json.loads(line)
            result.append({k: value[k] for k in ROW_FIELDS if k in value})
    if len(result) != item['rows'] or len({r['id'] for r in result}) != len(result):
        raise ValueError('row membership differs')
    return result


def probe_indices(rows, maximum=4096):
    """Keep every row of selected components for a fixed training-curve probe."""
    groups = {r['group_id'] for r in rows}
    chosen = set(sorted(groups, key=lambda g: hashlib.sha256(
        ('large-data-curve-probe-v1:' + g).encode()).digest())[:maximum])
    return [i for i, r in enumerate(rows) if r['group_id'] in chosen]


def slice_tensors(value, indices):
    ids = torch.tensor(indices, dtype=torch.long)
    inputs, target, weight = value
    return tuple(x[ids] for x in inputs), target[ids], weight[ids]


def selected_exposure(schedules, rows, step):
    prefixes = tuple(x[:step] if x is not None else None for x in schedules)
    result = exposure(prefixes)
    for name, schedule in zip(('natural', 'restart'), prefixes):
        if schedule is not None:
            indices = torch.unique(schedule).tolist()
            result[name]['components_seen'] = len({rows[name][i]['group_id'] for i in indices})
            result[name]['pool_rows'] = len(rows[name])
    return result


def load(root, cfg):
    bindings(root, cfg)
    audit = json.loads((root / cfg['inputs']['audit']['path']).read_text())
    manifest = json.loads((root / cfg['inputs']['import_manifest']['path']).read_text())
    if not audit.get('ready_for_exploratory_training') or manifest.get('schema') != 'jungle-labeled-transfer-import-v1':
        raise ValueError('source-preserving import gate failed')
    for name in ('c10000', 'c100000'):
        item = cfg['inputs'][name]
        if manifest['splits'][name] != item:
            raise ValueError('dataset not bound to the verified import')
    rows = {k: slim_rows(root, cfg['inputs'][k]) for k in ('natural', 'dev', 'c100000')}
    small = slim_rows(root, cfg['inputs']['c10000'])
    by_id = {r['id']: (i, r) for i, r in enumerate(rows['c100000'])}
    indices = []
    for r in small:
        if r['id'] not in by_id or r != by_id[r['id']][1]:
            raise ValueError('nested CUDA labels differ')
        indices.append(by_id[r['id']][0])
    rows['c10000'] = [rows['c100000'][i] for i in indices]
    return rows, indices, audit


def historical(root, cfg):
    document = json.loads((root / cfg['inputs']['old_result']['path']).read_text())
    verification = json.loads((root / cfg['inputs']['old_verification']['path']).read_text())
    if (not verification['passed'] or document['git_dirty'] or document['confirmation_opened']
            or document['new_teacher_calls'] or verification['training_result_sha256'] != cfg['inputs']['old_result']['sha256']):
        raise ValueError('historical baseline was not independently verified')
    result = []
    for source in document['trials']:
        if source['data_condition'] != 'R10':
            continue
        trial = copy.deepcopy(source)
        for key, digest in (('path', 'sha256'), ('checkpoint_path', 'checkpoint_sha256'), ('curve_path', 'curve_sha256')):
            if sha256_file(root / trial[key]) != trial[digest]:
                raise ValueError('historical selected model changed')
        for name in ('natural', 'restart'):
            if name in trial['scores']:
                trial['scores'][name] = compact(trial['scores'][name])
        trial['reused'] = True
        result.append(trial)
    if {(t['architecture'], t['seed']) for t in result} != {(a, s) for a in ARCHITECTURES for s in cfg['seeds']}:
        raise ValueError('historical 12-model inventory differs')
    return result


def run(root, protocol):
    root = Path(root); protocol = root / protocol
    cfg = committed_config(root, protocol)
    if (cfg['schema'] != 'jungle-large-data-training-v1' or cfg['architectures'] != ARCHITECTURES
            or cfg['checkpoints'] != CHECKPOINTS or cfg['seeds'] != [1729, 1730, 1731]
            or cfg['conditions'] != {'C10': 'c10000', 'C100': 'c100000'}
            or cfg['training'] != {'optimizer': 'Adam', 'learning_rate': .001, 'batch_size': 64,
                'threads': 2, 'mixed_batch': [48, 16], 'steps': 24576, 'short_steps': 6144,
                'selection': 'earliest strict minimum common dev component-equal KL'}):
        raise ValueError('frozen scale protocol differs')
    started = time.perf_counter(); deadline = started + cfg['limits']['seconds']
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    rows, small_indices, audit = load(root, cfg)
    old = historical(root, cfg)
    decisions = json.loads((root / cfg['inputs']['decisions']['path']).read_text())
    output = root / cfg['output']; output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'data-audit.json', audit)
    protocol_hash = sha256_file(protocol)
    trials = []; initial_p = {}
    probes = {k: probe_indices(rows[k]) for k in ('c10000', 'c100000')}
    write_json(output / 'curve-probes.json', {k: [rows[k][i]['id'] for i in indices] for k, indices in probes.items()})
    for architecture, spec in ARCHITECTURES.items():
        tensors = align_padding({k: _tensors(rows[k], spec) for k in ('natural', 'dev', 'c100000')})
        tensors['c10000'] = slice_tensors(tensors['c100000'], small_indices)
        for seed in cfg['seeds']:
            for condition, key in cfg['conditions'].items():
                tick = time.perf_counter(); name = architecture + '-' + condition
                folder = output / (name + '-seed' + str(seed)); folder.mkdir()
                rs = {'natural': rows['natural'], 'dev': rows['dev'], 'restart': rows[key]}
                data = {'natural': tensors['natural'], 'dev': tensors['dev'], 'restart': tensors[key]}
                probe = [rows[key][i] for i in probes[key]]
                probe_data = slice_tensors(tensors[key], probes[key])
                ds = {d: decision_sets(v, decisions) for d, v in rs.items() if d != 'restart'}
                model = initialize(spec, seed); initial = digest_state(model)
                prior = next(t for t in old if t['architecture'] == architecture and t['seed'] == seed)
                if initial != prior['initial_sha256']:
                    raise ValueError('old/new architecture initialization changed')
                if architecture in ('P-H128', 'PT-H128'):
                    p = probabilities(model, data['dev'][0], spec, deadline=deadline)
                    paired = (condition, seed)
                    if architecture == 'P-H128':
                        initial_p[paired] = p
                    elif np.max(np.abs(initial_p[paired] - p)) > 1e-7:
                        raise ValueError('P/PT initial functions differ')
                schedules = sample_schedule(rs['natural'], rs['restart'], seed, 24576)
                curve = []; best = {'S': None, 'L': None}

                def observe(step):
                    entry = {'step': step, 'scores': {}}
                    for domain in ('natural', 'dev'):
                        p = probabilities(model, data[domain][0], spec, deadline=deadline)
                        entry['scores'][domain] = compact(measure(rs[domain], p, ds[domain]))
                        if domain == 'dev':
                            _save_predictions(folder / f'step{step}-dev.json.gz', rs[domain], p)
                    p = probabilities(model, probe_data[0], spec, deadline=deadline)
                    entry['scores']['restart_probe'] = compact(measure(probe, p, []))
                    entry['train_objective_kl_probe'] = (.75 * entry['scores']['natural']['metrics']['teacher_kl']
                        + .25 * entry['scores']['restart_probe']['metrics']['teacher_kl'])
                    metric = entry['scores']['dev']['metrics']['teacher_kl']
                    curve.append(entry)
                    for budget in ('S', 'L'):
                        if budget == 'S' and step > 6144:
                            continue
                        if best[budget] is None or metric < best[budget]['metric']:
                            best[budget] = {'step': step, 'metric': metric, 'state': copy.deepcopy(model.state_dict())}
                    write_json(folder / 'curve.json', curve)
                    print(name, seed, 'checkpoint', step, 'devKL', round(metric, 6), flush=True)

                fit(model, data, schedules, CHECKPOINTS, observe, deadline)
                selected = {}; cached = {}
                for budget in ('S', 'L'):
                    choice = best[budget]; selected_dir = folder / budget; selected_dir.mkdir()
                    model.load_state_dict(choice['state']); model.eval()
                    if choice['step'] not in cached:
                        scores = {}; predicted = {}; forward_error = 0.
                        for domain in ('natural', 'dev', 'restart'):
                            p = probabilities(model, data[domain][0], spec, deadline=deadline)
                            actual = measure(rs[domain], p, ds.get(domain, []))
                            scores[domain] = actual if domain == 'dev' else compact(actual)
                            predicted[domain] = p
                            indices = _portable_indices(rs[domain], 128)
                            check = slice_tensors(data[domain], indices)
                            independent = probabilities(model, check[0], spec, independent=True, deadline=deadline)
                            forward_error = max(forward_error, float(np.abs(independent - p[indices]).max()))
                        cached[choice['step']] = scores, predicted, forward_error
                    scores, predicted, forward_error = cached[choice['step']]
                    for domain in rs:
                        _save_predictions(selected_dir / (domain + '-predictions.json.gz'), rs[domain], predicted[domain])
                    binding = {'protocol_sha256': protocol_hash, 'condition': name + '-' + budget,
                               'seed': seed, 'step': choice['step']}
                    _export(selected_dir / 'model.json', model, spec, binding)
                    portable = _portable(selected_dir / 'model.json', spec, binding); export_error = 0.
                    for domain in rs:
                        for i in _portable_indices(rs[domain], 32):
                            export_error = max(export_error, float(np.abs(np.asarray(portable.predict(rs[domain][i])) - predicted[domain][i]).max()))
                    if max(forward_error, export_error) > 1e-5:
                        raise ValueError('independent/export forward differs')
                    torch.save({'schema': 'jungle-large-data-checkpoint-v1', 'spec': spec, 'model': model.state_dict(),
                        'seed': seed, 'condition': binding['condition'], 'step': choice['step'],
                        'protocol_sha256': protocol_hash}, selected_dir / 'selected.pt')
                    selection = {'budget': budget, 'condition': binding['condition'], 'selected_step': choice['step'],
                        'selected_sha256': digest_state(model), 'binding': binding, 'scores': scores,
                        'exposure': selected_exposure(schedules, rs, choice['step']),
                        'independent_forward_error': forward_error, 'export_error': export_error,
                        'path': (selected_dir / 'model.json').relative_to(root).as_posix(),
                        'sha256': sha256_file(selected_dir / 'model.json'),
                        'checkpoint_path': (selected_dir / 'selected.pt').relative_to(root).as_posix(),
                        'checkpoint_sha256': sha256_file(selected_dir / 'selected.pt'),
                        'files_sha256': {p.name: sha256_file(p) for p in selected_dir.iterdir() if p.is_file()}}
                    selected[budget] = selection
                    del portable
                trial = {'condition': name, 'data_condition': condition, 'architecture': architecture,
                    'seed': seed, 'spec': spec, 'initial_sha256': initial, 'selections': selected,
                    'optimization_steps': 24576, 'parameters': sum(p.numel() for p in model.parameters()),
                    'exposure': selected_exposure(schedules, rs, 24576),
                    'curve_path': (folder / 'curve.json').relative_to(root).as_posix(),
                    'curve_sha256': sha256_file(folder / 'curve.json'),
                    'files_sha256': {p.name: sha256_file(p) for p in folder.iterdir() if p.is_file()},
                    'elapsed_seconds': time.perf_counter() - tick}
                write_json(folder / 'result.json', trial); trials.append(trial)
                write_json(output / 'completed-trials.json', trials)
                del model, best, cached, schedules, probe_data, predicted
                gc.collect()
                if sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) > cfg['limits']['artifact_bytes']:
                    raise ValueError('training storage budget exceeded')
        del tensors
        gc.collect()
    for seed in cfg['seeds']:
        for condition in cfg['conditions']:
            members = [t for t in trials if t['seed'] == seed and t['data_condition'] == condition]
            if any(t['exposure'] != members[0]['exposure'] for t in members):
                raise ValueError('cross-architecture sampling differs')
    report = {'schema': 'jungle-large-data-training-result-v1', **provenance(root, protocol),
        'trials': trials, 'historical': old, 'new_trials': len(trials), 'historical_trials': len(old),
        'optimization_steps_this_run': sum(t['optimization_steps'] for t in trials),
        'confirmation_opened': False, 'new_teacher_calls': 0,
        'teacher_scope': 'same CUDA teacher within primary scale contrast; imported row labels lack raw responses',
        'elapsed_seconds': time.perf_counter() - started}
    report['code_sha256'] = {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted((root / 'src/jungle_nnue').rglob('*.py'))}
    report['artifact_bytes'] = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    write_json(output / 'result.json', report)
    bindings(root, cfg)
    return report
