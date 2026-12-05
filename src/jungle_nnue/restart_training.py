"""Fixed-budget F1 comparison with explicit natural/restart sampling mass."""

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data.development import sha256_file
from .data.research import row_family
from .data.supervision_study import committed_config, group_mass, provenance
from .engine.teacher import write_json
from .features import extract_features
from .leaf_transfer_training import (read_rows, _initialize, _tensors, probabilities,
    measure, _save_predictions, _export, _portable, _portable_indices)
from .method_transfer import decision_sets, bindings
from .supervision_training import digest_state

SPEC = {'kind': 'f1'}
CHECKPOINTS = [0, 96, 192, 384, 768, 1152, 1536, 2304, 3072, 4608, 6144]


def check_nested(small, large):
    a = {r['request_key']: r for r in small}
    b = {r['request_key']: r for r in large}
    if len(a) != len(small) or len(b) != len(large) or not a.keys() <= b.keys():
        raise ValueError('restart request membership is not uniquely nested')
    if any(r != b[k] for k, r in a.items()):
        raise ValueError('nested restart state/label/provenance differs')


def check_isolation(rows):
    families = {s: {row_family(r) for r in rs} for s, rs in rows.items()}
    for a, b in [('natural', 'dev'), ('natural', 'r10000'), ('dev', 'r10000')]:
        for field in ('id', 'episode_id', 'group_id'):
            if {r[field] for r in rows[a]} & {r[field] for r in rows[b]}:
                raise ValueError('cross-domain identity overlap: ' + field)
        if families[a] & families[b]:
            raise ValueError('cross-domain board/mirror overlap: ' + a + '/' + b)
    return {s: len(v) for s, v in families.items()}


def load_inputs(root, cfg):
    bindings(root, cfg)
    rows = {s: read_rows(root, cfg['inputs'][s], 'dev' if s == 'dev' else 'train')
            for s in ('natural', 'dev', 'r2000', 'r10000')}
    check_nested(rows['r2000'], rows['r10000'])
    families = check_isolation(rows)
    spec = json.loads((root / cfg['inputs']['teacher_spec']['path']).read_text())
    build = json.loads((root / cfg['inputs']['teacher_build']['path']).read_text())
    if (spec['build_sha256'] != cfg['inputs']['teacher_build']['sha256']
            or spec['protocol_sha256'] != build['protocol_sha256']
            or spec['binary_sha256'] != build['binary_sha256']
            or spec['model_sha256'] != build['model_assets']['model_sha256']
            or spec['tuner_sha256'] != build['model_assets']['tuner_sha256']):
        raise ValueError('teacher identity differs from established standard teacher')
    old_protocol = json.loads((root / cfg['inputs']['old_labels_protocol']['path']).read_text())
    if old_protocol['inputs']['teacher_protocol']['sha256'] != spec['protocol_sha256']:
        raise ValueError('old/new teacher supervision differs')
    for r in rows['r10000']:
        p = r['position']; request = r['request']; proof = r['provenance']
        if (r['teacher_spec'] != spec or p['side'] != 1 or p['ply'] != 0 or p['no_capture'] != 0
                or request['mode'] != 'root' or request['visits'] != 64
                or request['moves'] != [] or request['initial'] != p
                or proof['restart_policy'] != 'standard-board-restart-400-200-v1'
                or proof['source_labels_reused'] is not False
                or proof['seal_sha256'] != cfg['seal_sha256']
                or proof['protection_sha256'] != cfg['protection_sha256']):
            raise ValueError('restart contract differs')
    audit = {'ready_for_training': True, 'nested_labels_identical': True,
             'cross_domain_overlap': 0, 'raw_archive_rescanned': False,
             'new_teacher_calls': 0, 'confirmation_opened': False, 'domains': {}}
    natural_support = {i for r in rows['natural'] for i in extract_features(r).active_ids}
    for name, rs in rows.items():
        mass = group_mass(rs)
        support = {i for r in rs for i in extract_features(r).active_ids}
        support |= natural_support if name.startswith('r') else set()
        audit['domains'][name] = {
            'rows': len(rs), 'components': len({r['group_id'] for r in rs}),
            'families': families[name],
            'target_wld_mean': np.average([r['target_wld'] for r in rs], axis=0, weights=mass).tolist(),
            'modal_classes': dict(Counter(int(np.argmax(r['target_wld'])) for r in rs)),
            'pieces': dict(Counter(sum(bool(x) for x in r['board']) for r in rs)),
            'ply_range': [min(r['position']['ply'] for r in rs), max(r['position']['ply'] for r in rs)],
            'active_addresses': len(support),
            'dev_rows_with_unseen_address': sum(not set(extract_features(r).active_ids) <= support for r in rows['dev'])}
    return rows, audit


def sample_schedule(natural, restart, seed, steps):
    """Sample each domain's existing component mass once; loss is unweighted."""
    generator = torch.Generator().manual_seed(seed)
    n = torch.multinomial(torch.tensor(group_mass(natural), dtype=torch.float64),
                          steps * 64, replacement=True, generator=generator).reshape(steps, 64)
    if not restart:
        return n, None
    generator = torch.Generator().manual_seed(seed + 1000000)
    r = torch.multinomial(torch.tensor(group_mass(restart), dtype=torch.float64),
                          steps * 16, replacement=True, generator=generator).reshape(steps, 16)
    return n[:, :48].contiguous(), r


def compact(value):
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items() if k != 'per_component'}
    return value


def fit(model, data, schedules, checkpoints, observe, deadline):
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    n, r = schedules
    observe(0)
    for step in range(1, len(n) + 1):
        if time.perf_counter() >= deadline:
            raise TimeoutError('training wall budget exceeded')
        model.train(); optimizer.zero_grad(set_to_none=True)
        indices = n[step - 1]
        inputs = tuple(x[indices] for x in data['natural'][0])
        targets = data['natural'][1][indices]
        if r is not None:
            indices = r[step - 1]
            inputs = tuple(torch.cat((x, y[indices])) for x, y in zip(inputs, data['restart'][0]))
            targets = torch.cat((targets, data['restart'][1][indices]))
        # Sampling already represents row weights and the 48/16 domain ratio.
        loss = -(targets * model(*inputs).log_softmax(1)).sum(1).mean()
        if not torch.isfinite(loss):
            raise ValueError('nonfinite restart training loss')
        loss.backward(); optimizer.step()
        if step in checkpoints:
            observe(step)
    return {name: {'samples': int(x.numel()), 'unique_rows_seen': len(torch.unique(x)),
                   'order_sha256': hashlib.sha256(x.numpy().tobytes()).hexdigest()}
            for name, x in [('natural', n), ('restart', r)] if x is not None}


def run(root, protocol):
    root = Path(root); protocol = root / protocol
    cfg = committed_config(root, protocol)
    if (cfg['schema'] != 'jungle-restart-training-v1' or cfg['seeds'] != [1729, 1730, 1731]
            or cfg['checkpoints'] != CHECKPOINTS or cfg['conditions'] != {'N': None, 'R2': 'r2000', 'R10': 'r10000'}):
        raise ValueError('frozen F1 restart comparison differs')
    started = time.perf_counter(); deadline = started + cfg['limits']['seconds']
    rows, audit = load_inputs(root, cfg)
    output = root / cfg['output']; output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'data-audit.json', audit)
    decisions = json.loads((root / cfg['inputs']['decisions']['path']).read_text())
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    tensors = {s: _tensors(rs, SPEC) for s, rs in rows.items()}
    trials = []
    for seed in cfg['seeds']:
        for condition, restart_key in cfg['conditions'].items():
            folder = output / (condition + '-seed' + str(seed)); folder.mkdir()
            rs = {'natural': rows['natural'], 'dev': rows['dev']}
            data = {'natural': tensors['natural'], 'dev': tensors['dev']}
            if restart_key:
                rs['restart'] = rows[restart_key]; data['restart'] = tensors[restart_key]
            ds = {s: decision_sets(v, decisions) for s, v in rs.items()}
            model = _initialize(SPEC, seed); initial = digest_state(model)
            curve = []; best = None

            def observe(step):
                nonlocal best
                entry = {'step': step, 'scores': {}}
                for domain, domain_rows in rs.items():
                    p = probabilities(model, data[domain][0], SPEC, deadline=deadline)
                    entry['scores'][domain] = compact(measure(domain_rows, p, ds[domain]))
                    _save_predictions(folder / f'step{step}-{domain}.json.gz', domain_rows, p)
                entry['train_objective_kl'] = entry['scores']['natural']['metrics']['teacher_kl']
                if restart_key:
                    entry['train_objective_kl'] = (.75 * entry['train_objective_kl']
                        + .25 * entry['scores']['restart']['metrics']['teacher_kl'])
                curve.append(entry)
                metric = entry['scores']['dev']['metrics']['teacher_kl']
                if best is None or metric < best['metric']:
                    best = {'step': step, 'metric': metric, 'state': copy.deepcopy(model.state_dict())}
                write_json(folder / 'curve.json', curve)

            schedules = sample_schedule(rs['natural'], rs.get('restart'), seed, max(CHECKPOINTS))
            exposure = fit(model, data, schedules, CHECKPOINTS, observe, deadline)
            model.load_state_dict(best['state']); model.eval()
            results = {}; forward_error = 0.; predictions = {}
            for domain, domain_rows in rs.items():
                p = probabilities(model, data[domain][0], SPEC, independent=True, deadline=deadline)
                actual = probabilities(model, data[domain][0], SPEC, deadline=deadline)
                forward_error = max(forward_error, float(np.abs(p - actual).max()))
                results[domain] = measure(domain_rows, p, ds[domain]); predictions[domain] = p
                _save_predictions(folder / (domain + '-predictions.json.gz'), domain_rows, p)
            binding = {'protocol_sha256': sha256_file(protocol), 'condition': condition, 'seed': seed, 'step': best['step']}
            _export(folder / 'model.json', model, SPEC, binding)
            portable = _portable(folder / 'model.json', SPEC, binding); export_error = 0.
            for domain, domain_rows in rs.items():
                for i in _portable_indices(domain_rows, 32):
                    export_error = max(export_error, float(np.abs(np.asarray(portable.predict(domain_rows[i])) - predictions[domain][i]).max()))
            if max(forward_error, export_error) > 1e-5:
                raise ValueError('independent F1/export forward differs')
            torch.save({'schema': 'jungle-restart-checkpoint-v1', 'spec': SPEC, 'model': model.state_dict(),
                        'seed': seed, 'condition': condition, 'step': best['step'],
                        'protocol_sha256': binding['protocol_sha256']}, folder / 'selected.pt')
            result = {'condition': condition, 'seed': seed, 'spec': SPEC, 'selected_step': best['step'],
                      'initial_sha256': initial, 'selected_sha256': digest_state(model),
                      'protocol_sha256': binding['protocol_sha256'], 'exposure': exposure,
                      'optimization_steps': max(CHECKPOINTS), 'parameters': sum(p.numel() for p in model.parameters()),
                      'independent_forward_error': forward_error, 'export_error': export_error,
                      'scores': results, 'path': (folder / 'model.json').relative_to(root).as_posix(),
                      'sha256': sha256_file(folder / 'model.json'),
                      'checkpoint_path': (folder / 'selected.pt').relative_to(root).as_posix(),
                      'checkpoint_sha256': sha256_file(folder / 'selected.pt')}
            write_json(folder / 'result.json', result); trials.append(result)
            print(condition, seed, 'step', best['step'], 'devKL', round(best['metric'], 6), flush=True)
    for seed in cfg['seeds']:
        members = [r for r in trials if r['seed'] == seed]
        if len({r['initial_sha256'] for r in members}) != 1:
            raise ValueError('paired F1 initialization differs')
        mixed = [r for r in members if r['condition'] != 'N']
        if mixed[0]['exposure']['natural'] != mixed[1]['exposure']['natural']:
            raise ValueError('paired natural-domain exposure differs')
    report = {'schema': 'jungle-restart-training-result-v1', **provenance(root, protocol),
              'trials': trials, 'confirmation_opened': False, 'new_teacher_calls': 0,
              'optimization_steps': sum(r['optimization_steps'] for r in trials),
              'elapsed_seconds': time.perf_counter() - started, 'data_audit': audit}
    report['artifact_bytes'] = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    if report['artifact_bytes'] > cfg['limits']['artifact_bytes']:
        raise ValueError('training storage budget exceeded')
    write_json(output / 'result.json', report)
    bindings(root, cfg)
    return report
