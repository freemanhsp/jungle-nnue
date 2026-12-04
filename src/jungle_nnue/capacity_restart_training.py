"""Fixed data/sampling comparison of existing F1 and P/PT structures."""

import copy
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .data.development import sha256_file
from .data.supervision_study import committed_config, provenance
from .engine.teacher import write_json
from .features import FEATURE_SCHEMA
from .leaf_transfer_training import (_tensors, probabilities, measure, _save_predictions,
    _read_predictions, _export, _portable, _portable_indices)
from .method_transfer import bindings, decision_sets
from .restart_training import load_inputs, sample_schedule, compact, fit, CHECKPOINTS
from .supervision_training import StudyNetwork, digest_state

ARCHITECTURES = {
    'F1-H64': {'kind': 'f1', 'hidden': 64},
    'F1-H512': {'kind': 'f1', 'hidden': 512},
    'P-H128': {'kind': 'transfer', 'hidden': 128, 'relations': 'none', 'mirror': True},
    'PT-H128': {'kind': 'transfer', 'hidden': 128, 'relations': 'both', 'mirror': True}}

TRAINING = {'optimizer': 'Adam', 'learning_rate': .001, 'batch_size': 64,
            'threads': 2, 'mixed_batch': [48, 16], 'steps': 6144,
            'selection': 'earliest strict minimum common dev component-equal KL'}


def initialize(spec, seed):
    if spec['kind'] == 'transfer':
        from .pikafish_transfer.model import TransferNetwork
        return TransferNetwork({k: v for k, v in spec.items() if k != 'kind'}, seed=seed)
    # The standard F1 control starts every square of one animal at the same vector.
    torch.manual_seed(seed)
    model = StudyNetwork({'input': 'full', 'hidden': spec['hidden'], 'schema': FEATURE_SCHEMA})
    with torch.no_grad():
        base = model.core.pieces.weight[::63].clone()
        model.core.pieces.weight.copy_(base.repeat_interleave(63, dim=0))
    return model


def align_padding(data):
    """Inactive padding must not change a row; domains can have different maxima."""
    maximum = max(x[0][0].shape[-1] for x in data.values())
    result = {}
    for name, (inputs, target, weight) in data.items():
        ids, mask, context = inputs
        pad = maximum - ids.shape[-1]
        if pad:
            ids = torch.nn.functional.pad(ids, (0, pad))
            mask = torch.nn.functional.pad(mask, (0, pad))
        result[name] = ((ids, mask, context), target, weight)
    return result


def exposure(schedules):
    return {name: {'samples': int(x.numel()), 'unique_rows_seen': len(torch.unique(x)),
                  'order_sha256': hashlib.sha256(x.numpy().tobytes()).hexdigest()}
            for name, x in zip(('natural', 'restart'), schedules) if x is not None}


def check_reuse(old_cfg, cfg, report):
    for key in ('inputs', 'seal_sha256', 'protection_sha256', 'seeds', 'checkpoints'):
        if old_cfg[key] != cfg[key]:
            raise ValueError('baseline reuse contract differs: ' + key)
    if (old_cfg['conditions'] != {'N': None, 'R2': 'r2000', 'R10': 'r10000'}
            or cfg['conditions'] != {'N': None, 'R10': 'r10000'}
            or report['git_dirty'] or report['confirmation_opened'] or report['new_teacher_calls']):
        raise ValueError('baseline provenance differs')


def reuse(root, cfg, rows, decisions):
    item = cfg['reuse']; old_path = root / item['protocol']['path']
    for bound in item.values():
        if sha256_file(root / bound['path']) != bound['sha256']:
            raise ValueError('reuse file binding differs')
    old = json.loads(old_path.read_text())
    report = json.loads((root / item['result']['path']).read_text())
    verification = json.loads((root / item['verification']['path']).read_text())
    check_reuse(old, cfg, report)
    if (report['protocol_sha256'] != sha256_file(old_path) or not verification['passed']
            or verification['training_result_sha256'] != item['result']['sha256']):
        raise ValueError('baseline verification identity differs')
    for path, digest in report['code_sha256'].items():
        if sha256_file(root / path) != digest:
            raise ValueError('baseline implementation changed: ' + path)
    trials = []
    for source in report['trials']:
        if source['condition'] not in cfg['conditions']:
            continue
        trial = copy.deepcopy(source)
        trial.update(architecture='F1-H64', spec=ARCHITECTURES['F1-H64'], reused=True,
                     data_condition=source['condition'], condition='F1-H64-' + source['condition'])
        folder = (root / trial['path']).parent
        if (sha256_file(root / trial['path']) != trial['sha256']
                or sha256_file(root / trial['checkpoint_path']) != trial['checkpoint_sha256']):
            raise ValueError('baseline model changed')
        model = initialize(trial['spec'], trial['seed'])
        if digest_state(model) != trial['initial_sha256']:
            raise ValueError('baseline initializer differs')
        restart = rows['r10000'] if source['condition'] == 'R10' else None
        if exposure(sample_schedule(rows['natural'], restart, trial['seed'], max(CHECKPOINTS))) != trial['exposure']:
            raise ValueError('baseline sampling differs')
        for name, rs in [('natural', rows['natural']), ('dev', rows['dev']), ('restart', restart)]:
            if rs is None:
                continue
            p = _read_predictions(folder / (name + '-predictions.json.gz'), rs)
            if measure(rs, p, decision_sets(rs, decisions)) != trial['scores'][name]:
                raise ValueError('baseline saved prediction metrics differ')
        trial['curve_path'] = (folder / 'curve.json').relative_to(root).as_posix()
        trial['curve_sha256'] = sha256_file(root / trial['curve_path'])
        trial['binding'] = json.loads((root / trial['path']).read_text())['provenance']
        trials.append(trial)
    if {(t['data_condition'], t['seed']) for t in trials} != {(c, s) for c in cfg['conditions'] for s in cfg['seeds']}:
        raise ValueError('baseline inventory differs')
    return trials


def summary(trials):
    result = {}
    for condition in sorted({t['condition'] for t in trials}):
        ts = [t for t in trials if t['condition'] == condition]
        result[condition] = {'parameters': ts[0]['parameters'],
            'selected_steps': [t['selected_step'] for t in ts], 'seeds': [t['seed'] for t in ts]}
        for domain in ts[0]['scores']:
            result[condition][domain] = {k: float(np.mean([t['scores'][domain]['metrics'][k] for t in ts]))
                for k in ('teacher_kl', 'teacher_cross_entropy', 'utility_mse')}
        for field in ('decisions', 'same_inventory_decisions'):
            result[condition][field] = {k: float(np.mean([t['scores']['dev'][field][k] for t in ts]))
                for k in ('teacher_utility_regret', 'top_choice_accuracy', 'decision_groups', 'components')
                if k in ts[0]['scores']['dev'][field]}
    return result


def run(root, protocol):
    root = Path(root); protocol = root / protocol
    cfg = committed_config(root, protocol)
    if (cfg['schema'] != 'jungle-capacity-restart-training-v1'
            or cfg['architectures'] != ARCHITECTURES or cfg['checkpoints'] != CHECKPOINTS
            or cfg['seeds'] != [1729, 1730, 1731] or cfg['conditions'] != {'N': None, 'R10': 'r10000'}
            or cfg['training'] != TRAINING or cfg['limits'] != {'seconds': 3600, 'artifact_bytes': 2000000000}):
        raise ValueError('frozen capacity comparison differs')
    started = time.perf_counter(); deadline = started + cfg['limits']['seconds']
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    rows, audit = load_inputs(root, cfg)
    decisions = json.loads((root / cfg['inputs']['decisions']['path']).read_text())
    output = root / cfg['output']; output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'data-audit.json', audit)
    trials = reuse(root, cfg, rows, decisions)
    protocol_hash = sha256_file(protocol)
    initial_p = {}
    for architecture, spec in ARCHITECTURES.items():
        if architecture == 'F1-H64':
            continue
        tensors = align_padding({s: _tensors(rows[s], spec) for s in ('natural', 'dev', 'r10000')})
        for seed in cfg['seeds']:
            for condition, restart_key in cfg['conditions'].items():
                tick = time.perf_counter(); name = architecture + '-' + condition
                folder = output / (name + '-seed' + str(seed)); folder.mkdir()
                rs = {'natural': rows['natural'], 'dev': rows['dev']}
                data = {'natural': tensors['natural'], 'dev': tensors['dev']}
                if restart_key:
                    rs['restart'] = rows[restart_key]; data['restart'] = tensors[restart_key]
                ds = {s: decision_sets(v, decisions) for s, v in rs.items()}
                model = initialize(spec, seed); initial = digest_state(model)
                # Full shared P and tail initialization must match before T learns.
                if architecture in ('P-H128', 'PT-H128') and condition == 'N':
                    p = probabilities(model, data['dev'][0], spec, deadline=deadline)
                    if architecture == 'P-H128':
                        initial_p[seed] = p
                    elif np.max(np.abs(initial_p[seed] - p)) > 1e-7:
                        raise ValueError('P/PT initial functions differ')
                curve = []; best = None

                def observe(step):
                    nonlocal best
                    entry = {'step': step, 'scores': {}}
                    for domain, domain_rows in rs.items():
                        p = probabilities(model, data[domain][0], spec, deadline=deadline)
                        entry['scores'][domain] = compact(measure(domain_rows, p, ds[domain]))
                        _save_predictions(folder / f'step{step}-{domain}.json.gz', domain_rows, p)
                    kl = entry['scores']['natural']['metrics']['teacher_kl']
                    entry['train_objective_kl'] = (.75 * kl + .25 * entry['scores']['restart']['metrics']['teacher_kl']) if restart_key else kl
                    curve.append(entry)
                    metric = entry['scores']['dev']['metrics']['teacher_kl']
                    if best is None or metric < best['metric']:
                        best = {'step': step, 'metric': metric, 'state': copy.deepcopy(model.state_dict())}
                    write_json(folder / 'curve.json', curve)
                    print(name, seed, 'checkpoint', step, 'devKL', round(metric, 6), flush=True)

                schedules = sample_schedule(rs['natural'], rs.get('restart'), seed, max(CHECKPOINTS))
                seen = fit(model, data, schedules, CHECKPOINTS, observe, deadline)
                model.load_state_dict(best['state']); model.eval()
                results = {}; forward_error = 0.; predictions = {}
                for domain, domain_rows in rs.items():
                    p = probabilities(model, data[domain][0], spec, independent=True, deadline=deadline)
                    actual = probabilities(model, data[domain][0], spec, deadline=deadline)
                    forward_error = max(forward_error, float(np.abs(p - actual).max()))
                    results[domain] = measure(domain_rows, p, ds[domain]); predictions[domain] = p
                    _save_predictions(folder / (domain + '-predictions.json.gz'), domain_rows, p)
                binding = {'protocol_sha256': protocol_hash, 'condition': name, 'seed': seed, 'step': best['step']}
                _export(folder / 'model.json', model, spec, binding)
                portable = _portable(folder / 'model.json', spec, binding); export_error = 0.
                for domain, domain_rows in rs.items():
                    for i in _portable_indices(domain_rows, 32):
                        export_error = max(export_error, float(np.abs(np.asarray(portable.predict(domain_rows[i])) - predictions[domain][i]).max()))
                if max(forward_error, export_error) > 1e-5:
                    raise ValueError('independent/export forward differs')
                torch.save({'schema': 'jungle-capacity-restart-checkpoint-v1', 'spec': spec, 'model': model.state_dict(),
                    'seed': seed, 'condition': name, 'step': best['step'], 'protocol_sha256': protocol_hash}, folder / 'selected.pt')
                trial = {'condition': name, 'data_condition': condition, 'architecture': architecture,
                    'seed': seed, 'spec': spec, 'reused': False, 'selected_step': best['step'],
                    'initial_sha256': initial, 'selected_sha256': digest_state(model), 'binding': binding,
                    'protocol_sha256': protocol_hash, 'exposure': seen, 'optimization_steps': max(CHECKPOINTS),
                    'parameters': sum(p.numel() for p in model.parameters()), 'independent_forward_error': forward_error,
                    'export_error': export_error, 'scores': results, 'path': (folder / 'model.json').relative_to(root).as_posix(),
                    'sha256': sha256_file(folder / 'model.json'), 'checkpoint_path': (folder / 'selected.pt').relative_to(root).as_posix(),
                    'checkpoint_sha256': sha256_file(folder / 'selected.pt'),
                    'curve_path': (folder / 'curve.json').relative_to(root).as_posix(), 'curve_sha256': sha256_file(folder / 'curve.json'),
                    'elapsed_seconds': time.perf_counter() - tick}
                trial['files_sha256'] = {p.name: sha256_file(p) for p in folder.iterdir() if p.is_file()}
                write_json(folder / 'result.json', trial); trials.append(trial)
                write_json(output / 'completed-trials.json', trials)
                del model, portable, best
                if sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) > cfg['limits']['artifact_bytes']:
                    raise ValueError('training storage budget exceeded')
        del tensors
    for seed in cfg['seeds']:
        for condition in cfg['conditions']:
            matched = [t for t in trials if t['seed'] == seed and t['data_condition'] == condition]
            if any(t['exposure'] != matched[0]['exposure'] for t in matched):
                raise ValueError('cross-architecture sampling differs')
        for architecture in ARCHITECTURES:
            if len({t['initial_sha256'] for t in trials if t['seed'] == seed and t['architecture'] == architecture}) != 1:
                raise ValueError('within-architecture N/R10 initialization differs')
    report = {'schema': 'jungle-capacity-restart-training-result-v1', **provenance(root, protocol),
        'trials': trials, 'summary': summary(trials), 'confirmation_opened': False, 'new_teacher_calls': 0,
        'optimization_steps_this_run': sum(t['optimization_steps'] for t in trials if not t['reused']),
        'reused_trials': sum(t['reused'] for t in trials), 'matched_initial_functions': True,
        'elapsed_seconds': time.perf_counter() - started, 'data_audit': audit,
        'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                        'numpy': np.__version__, 'platform': platform.platform(), 'torch_threads': torch.get_num_threads()}}
    # Include nested feature, export, inference and engine implementations.
    report['code_sha256'] = {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted((root / 'src/jungle_nnue').rglob('*.py'))}
    report['artifact_bytes'] = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    write_json(output / 'result.json', report); bindings(root, cfg)
    return report
