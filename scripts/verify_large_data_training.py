"""Verify saved 10k/100k study arithmetic without inference or optimization."""

import argparse
from collections import defaultdict
import copy
import gc
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.capacity_restart_training import initialize
from verify_capacity_restart import compare, scores, sha256, state_digest


ARCHITECTURES = {
    'F1-H64': {'kind': 'f1', 'hidden': 64},
    'F1-H512': {'kind': 'f1', 'hidden': 512},
    'P-H128': {'kind': 'transfer', 'hidden': 128, 'relations': 'none', 'mirror': True},
    'PT-H128': {'kind': 'transfer', 'hidden': 128, 'relations': 'both', 'mirror': True}}
PARAMETERS = {'F1-H64': 65859, 'F1-H512': 526851, 'P-H128': 136291, 'PT-H128': 3742819}
CHECKPOINTS = [0, 96, 192, 384, 768, 1152, 1536, 2304, 3072, 4608,
               6144, 9216, 12288, 18432, 24576]
ROW_FIELDS = ('schema', 'dataset_schema', 'id', 'episode_id', 'group_id', 'position',
              'board', 'common_globals', 'history', 'rules', 'split', 'target_wld',
              'weight', 'sample_kind', 'sample_arm', 'arm')
TRAINING = {'optimizer': 'Adam', 'learning_rate': .001, 'batch_size': 64,
            'threads': 2, 'mixed_batch': [48, 16], 'steps': 24576, 'short_steps': 6144,
            'selection': 'earliest strict minimum common dev component-equal KL'}


def compact(value):
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items() if k != 'per_component'}
    return value


def read_rows(path, expected):
    """Stream full source rows, retaining only training fields and raw row hashes."""
    rows, raw_hashes = [], {}
    with path.open('rb') as stream:
        for raw in stream:
            row = json.loads(raw)
            if row['id'] in raw_hashes:
                raise ValueError('duplicate row identity: ' + str(path))
            raw_hashes[row['id']] = hashlib.sha256(raw).hexdigest()
            rows.append({k: row[k] for k in ROW_FIELDS if k in row})
    if len(rows) != expected['rows'] or not rows:
        raise ValueError('row inventory differs: ' + str(path))
    return rows, raw_hashes


def independent_schedule(natural, restart, seed, steps):
    """Recreate component-equal sampling; do not call production sampling code."""
    def mass(rows):
        totals = defaultdict(float)
        for row in rows:
            totals[row['group_id']] += row['weight']
        return torch.tensor([row['weight'] / totals[row['group_id']] / len(totals)
                             for row in rows], dtype=torch.float64)

    generator = torch.Generator().manual_seed(seed)
    natural_schedule = torch.multinomial(mass(natural), steps * 64, replacement=True,
        generator=generator).reshape(steps, 64)[:, :48].contiguous()
    generator = torch.Generator().manual_seed(seed + 1000000)
    restart_schedule = torch.multinomial(mass(restart), steps * 16, replacement=True,
        generator=generator).reshape(steps, 16)
    return natural_schedule, restart_schedule


def independent_exposure(schedules, rows, step):
    result = {}
    for name, schedule in zip(('natural', 'restart'), schedules):
        prefix = schedule[:step].numpy()
        indices = np.unique(prefix)
        result[name] = {'samples': int(prefix.size), 'unique_rows_seen': len(indices),
            'order_sha256': hashlib.sha256(prefix.tobytes()).hexdigest(),
            'components_seen': len({rows[name][int(i)]['group_id'] for i in indices}),
            'pool_rows': len(rows[name])}
    return result


def probe_indices(rows):
    groups = {row['group_id'] for row in rows}
    chosen = set(sorted(groups, key=lambda group: hashlib.sha256(
        ('large-data-curve-probe-v1:' + group).encode()).digest())[:4096])
    return [i for i, row in enumerate(rows) if row['group_id'] in chosen]


def export_matches_checkpoint(document, checkpoint, spec, binding):
    """Compare serialized weights directly, without running either model."""
    if document['provenance'] != binding or document['classes'] != ['win', 'loss', 'draw']:
        raise ValueError('portable model binding differs')
    if spec['kind'] == 'f1':
        names = {'pieces': 'core.pieces.weight', 'context': 'core.context.weight',
            'hidden_bias': 'core.hidden_bias', 'output': 'core.output.weight',
            'output_bias': 'core.output.bias'}
        if (document['hidden'] != spec['hidden'] or document['activation'] != 'clip_0_1'
                or document['source_dtype'] != 'float32'):
            raise ValueError('F1 export numerical contract differs')
    else:
        names = {name: name for name in checkpoint['model']}
        if document['spec'] != {k: v for k, v in spec.items() if k != 'kind'}:
            raise ValueError('transfer export specification differs')
    if set(document['weights']) != set(names) or set(names.values()) != set(checkpoint['model']):
        raise ValueError('export/checkpoint weight inventory differs')
    for name, state_name in names.items():
        exported = np.asarray(document['weights'][name], dtype=np.float64)
        actual = checkpoint['model'][state_name].detach().cpu().numpy()
        if (exported.shape != actual.shape or not np.isfinite(exported).all()
                or not np.isfinite(actual).all() or not np.array_equal(exported, actual)):
            raise ValueError('export/checkpoint weights differ: ' + state_name)


def run(root, protocol, seconds=1800):
    root = Path(root).resolve()
    started = time.perf_counter()
    deadline = started + seconds
    torch.set_num_threads(2)
    checked_hashes = 0

    def check_time():
        if time.perf_counter() >= deadline:
            raise TimeoutError('saved verification exceeded its wall budget')

    def path(value):
        candidate = (root / value).resolve()
        candidate.relative_to(root)
        return candidate

    def bound(value, digest, size=None):
        nonlocal checked_hashes
        check_time()
        candidate = path(value)
        if sha256(candidate) != digest or size is not None and candidate.stat().st_size != size:
            raise ValueError('bound file changed: ' + str(value))
        checked_hashes += 1
        return candidate

    protocol = path(protocol)
    cfg = json.loads(protocol.read_text())
    if (cfg['schema'] != 'jungle-large-data-training-v1' or cfg['architectures'] != ARCHITECTURES
            or cfg['checkpoints'] != CHECKPOINTS or cfg['seeds'] != [1729, 1730, 1731]
            or cfg['conditions'] != {'C10': 'c10000', 'C100': 'c100000'}
            or cfg['training'] != TRAINING):
        raise ValueError('frozen scale protocol differs')
    inputs = {'natural', 'dev', 'c10000', 'c100000', 'decisions', 'audit',
              'import_manifest', 'old_result', 'old_verification'}
    if set(cfg['inputs']) != inputs:
        raise ValueError('unexpected input; verifier only permits declared train/dev and metadata')
    folder = path(cfg['output'])
    result_path = folder / 'result.json'
    result = json.loads(result_path.read_text())
    protocol_hash = sha256(protocol)
    if (result['schema'] != 'jungle-large-data-training-result-v1'
            or result['protocol_sha256'] != protocol_hash or result['git_dirty']
            or result['confirmation_opened'] or result['new_teacher_calls']):
        raise ValueError('training result identity differs')
    committed = subprocess.check_output(['git', 'show', result['git_head'] + ':' +
        protocol.relative_to(root).as_posix()], cwd=root)
    if committed != protocol.read_bytes():
        raise ValueError('protocol is not the recorded committed version')
    code_files = {p.relative_to(root).as_posix() for p in (root / 'src/jungle_nnue').rglob('*.py')}
    if set(result['code_sha256']) != code_files:
        raise ValueError('training source inventory differs')
    for name, digest in result['code_sha256'].items():
        bound(name, digest)
        original = subprocess.check_output(['git', 'show', result['git_head'] + ':' + name], cwd=root)
        if hashlib.sha256(original).hexdigest() != digest:
            raise ValueError('source is not the recorded committed version: ' + name)
    for item in cfg['inputs'].values():
        bound(item['path'], item['sha256'], item.get('bytes'))

    audit = json.loads(path(cfg['inputs']['audit']['path']).read_text())
    manifest = json.loads(path(cfg['inputs']['import_manifest']['path']).read_text())
    if (not audit.get('passed') or not audit.get('ready_for_exploratory_training')
            or audit.get('confirmation_opened') or audit.get('teacher_calls')
            or not audit.get('nested_labels_identical')
            or manifest.get('schema') not in ('jungle-labeled-transfer-import-v1',
                                              'jungle-labeled-transfer-import-result-v1')):
        raise ValueError('source import gate failed')
    imported = manifest.get('splits', manifest.get('files', {}))
    for name in ('c10000', 'c100000'):
        if imported.get(name) != cfg['inputs'][name]:
            raise ValueError('training labels differ from the pinned import: ' + name)
    if json.loads((folder / 'data-audit.json').read_text()) != audit:
        raise ValueError('saved source audit differs')
    rows = {}
    raw_hashes = {}
    for name in ('natural', 'dev', 'c100000', 'c10000'):
        rows[name], raw_hashes[name] = read_rows(path(cfg['inputs'][name]['path']), cfg['inputs'][name])
    large = {row['id']: row for row in rows['c100000']}
    for row in rows['c10000']:
        if (large.get(row['id']) != row
                or raw_hashes['c10000'][row['id']] != raw_hashes['c100000'].get(row['id'])):
            raise ValueError('nested source row/state/label bytes differ')
    del raw_hashes, large
    for other in ('natural', 'c100000'):
        for field in ('id', 'group_id', 'episode_id'):
            if {r[field] for r in rows[other]} & {r[field] for r in rows['dev']}:
                raise ValueError('train/dev identity overlap: ' + other + '/' + field)
    decisions = json.loads(path(cfg['inputs']['decisions']['path']).read_text())
    old = json.loads(path(cfg['inputs']['old_result']['path']).read_text())
    old_verification = json.loads(path(cfg['inputs']['old_verification']['path']).read_text())
    if (not old_verification['passed'] or old['git_dirty'] or old['confirmation_opened']
            or old['new_teacher_calls']
            or old_verification['training_result_sha256'] != cfg['inputs']['old_result']['sha256']):
        raise ValueError('historical result lacks pinned independent verification')
    historical = []
    for source in old['trials']:
        if source['data_condition'] != 'R10':
            continue
        trial = copy.deepcopy(source)
        for name in ('natural', 'restart'):
            if name in trial['scores']:
                trial['scores'][name] = compact(trial['scores'][name])
        trial['reused'] = True
        for key, digest in (('path', 'sha256'), ('checkpoint_path', 'checkpoint_sha256'),
                            ('curve_path', 'curve_sha256')):
            bound(trial[key], trial[digest])
        historical.append(trial)
    expected_old = {(a, seed) for a in ARCHITECTURES for seed in cfg['seeds']}
    if (len(historical) != 12 or {(t['architecture'], t['seed']) for t in historical} != expected_old
            or result['historical'] != historical or result['historical_trials'] != 12):
        raise ValueError('historical 12-model inventory or reuse differs')
    expected = {(a, condition, seed) for a in ARCHITECTURES
                for condition in cfg['conditions'] for seed in cfg['seeds']}
    actual = [(t['architecture'], t['data_condition'], t['seed']) for t in result['trials']]
    if (len(actual) != 24 or len(set(actual)) != 24 or set(actual) != expected
            or result['new_trials'] != 24 or result['optimization_steps_this_run'] != 24 * 24576
            or sum(t['optimization_steps'] for t in result['trials']) != 24 * 24576):
        raise ValueError('24-trial inventory or optimization budget differs')
    if json.loads((folder / 'completed-trials.json').read_text()) != result['trials']:
        raise ValueError('completed-trial journal differs')
    probe = {name: probe_indices(rows[name]) for name in ('c10000', 'c100000')}
    probe_path = folder / 'curve-probes.json'
    expected_probes = {name: [rows[name][i]['id'] for i in indices] for name, indices in probe.items()}
    if json.loads(probe_path.read_text()) != expected_probes:
        raise ValueError('component-complete curve probe membership differs')
    schedules = {}
    exposures = {}
    for condition, key in cfg['conditions'].items():
        for seed in cfg['seeds']:
            check_time()
            schedules[condition, seed] = independent_schedule(rows['natural'], rows[key], seed, 24576)
    # The natural-domain random stream must be identical at both data scales.
    for seed in cfg['seeds']:
        if not torch.equal(schedules['C10', seed][0], schedules['C100', seed][0]):
            raise ValueError('natural sample stream changed between scales')
    maximum = 0.
    prediction_count = 0
    restored = []
    selected_records = []
    curve_records = []
    initial_predictions = {}
    selected_exposures = {}

    def saved(pathname, domain_rows, decision_list):
        nonlocal prediction_count
        check_time()
        with gzip.open(pathname, 'rt') as stream:
            document = json.load(stream)
        if set(document) != {'ids', 'probabilities'} or document['ids'] != [r['id'] for r in domain_rows]:
            raise ValueError('saved prediction identity differs: ' + str(pathname))
        prediction_count += 1
        p = np.asarray(document['probabilities'], dtype=np.float64)
        return scores(domain_rows, p, decision_list), p

    maximum_probe_difference = 0.
    for trial in result['trials']:
        check_time()
        architecture, condition, seed = trial['architecture'], trial['data_condition'], trial['seed']
        name = architecture + '-' + condition
        directory = folder / (name + '-seed' + str(seed))
        spec = ARCHITECTURES[architecture]
        if (trial['condition'] != name or trial['spec'] != spec or trial['optimization_steps'] != 24576
                or trial['parameters'] != PARAMETERS[architecture]
                or path(trial['curve_path']) != directory / 'curve.json'):
            raise ValueError('trial identity/parameter count differs')
        expected_files = {'curve.json'} | {f'step{step}-dev.json.gz' for step in CHECKPOINTS}
        if (set(trial['files_sha256']) != expected_files
                or {p.name for p in directory.iterdir() if p.is_file()} != expected_files | {'result.json'}
                or {p.name for p in directory.iterdir() if p.is_dir()} != {'S', 'L'}):
            raise ValueError('saved trial file inventory differs')
        for filename, digest in trial['files_sha256'].items():
            bound(directory / filename, digest)
        bound(trial['curve_path'], trial['curve_sha256'])
        if json.loads((directory / 'result.json').read_text()) != trial:
            raise ValueError('per-trial result differs')
        rs = {'natural': rows['natural'], 'dev': rows['dev'],
              'restart': rows[cfg['conditions'][condition]]}
        schedule = schedules[condition, seed]
        exposure_rows = {'natural': rs['natural'], 'restart': rs['restart']}
        exposure_key = condition, seed, 24576
        if exposure_key not in exposures:
            exposures[exposure_key] = independent_exposure(schedule, exposure_rows, 24576)
        maximum = max(maximum, compare(exposures[exposure_key], trial['exposure']))
        curve = json.loads((directory / 'curve.json').read_text())
        if [entry['step'] for entry in curve] != CHECKPOINTS:
            raise ValueError('checkpoint inventory differs')
        best = {'S': None, 'L': None}
        recomputed_dev = {}
        for entry in curve:
            step = entry['step']
            if set(entry['scores']) != {'natural', 'dev', 'restart_probe'}:
                raise ValueError('curve metric domain inventory differs')
            dev, p = saved(directory / f'step{step}-dev.json.gz', rows['dev'], decisions)
            maximum = max(maximum, compare(dev, entry['scores']['dev'], compact=True))
            recomputed_dev[step] = dev
            metric = dev['metrics']['teacher_kl']
            for budget in ('S', 'L'):
                if budget == 'S' and step > 6144:
                    continue
                if best[budget] is None or metric < best[budget][1]:
                    best[budget] = step, metric
            objective = (.75 * entry['scores']['natural']['metrics']['teacher_kl']
                         + .25 * entry['scores']['restart_probe']['metrics']['teacher_kl'])
            maximum = max(maximum, compare(objective, entry['train_objective_kl_probe']))
            curve_records.append({'architecture': architecture, 'data_condition': condition,
                'seed': seed, 'step': step, **compact(dev['metrics'])})
            if step == 0:
                paired = architecture, seed
                if paired in initial_predictions and not np.array_equal(p, initial_predictions[paired]):
                    raise ValueError('initial prediction changed between scales')
                initial_predictions[paired] = p.copy()
                if architecture == 'PT-H128':
                    if np.max(np.abs(initial_predictions['P-H128', seed] - p)) > 1e-7:
                        raise ValueError('matched P/PT initial functions differ')
            del p
        if set(trial['selections']) != {'S', 'L'}:
            raise ValueError('short/long selection inventory differs')
        model = initialize(spec, seed)
        prior = next(t for t in historical if t['architecture'] == architecture and t['seed'] == seed)
        if state_digest(model) != trial['initial_sha256'] or trial['initial_sha256'] != prior['initial_sha256']:
            raise ValueError('new/old initialized state differs')
        count = sum(p.numel() for p in model.parameters())
        if count != PARAMETERS[architecture]:
            raise ValueError('restored architecture parameter count differs')
        for budget, selection in trial['selections'].items():
            step = selection['selected_step']
            binding = {'protocol_sha256': protocol_hash, 'condition': name + '-' + budget,
                       'seed': seed, 'step': step}
            selected_dir = directory / budget
            if (selection['budget'] != budget or selection['condition'] != binding['condition']
                    or selection['binding'] != binding or step != best[budget][0]
                    or step > (6144 if budget == 'S' else 24576)
                    or path(selection['path']) != selected_dir / 'model.json'
                    or path(selection['checkpoint_path']) != selected_dir / 'selected.pt'):
                raise ValueError('earliest strict dev checkpoint selection differs')
            names = {'model.json', 'selected.pt', 'natural-predictions.json.gz',
                     'dev-predictions.json.gz', 'restart-predictions.json.gz'}
            if (set(selection['files_sha256']) != names
                    or {p.name for p in selected_dir.iterdir()} != names):
                raise ValueError('selection file inventory differs')
            for filename, digest in selection['files_sha256'].items():
                bound(selected_dir / filename, digest)
            bound(selection['path'], selection['sha256'])
            bound(selection['checkpoint_path'], selection['checkpoint_sha256'])
            cp = torch.load(selected_dir / 'selected.pt', map_location='cpu', weights_only=True)
            if (set(cp) != {'schema', 'spec', 'model', 'seed', 'condition', 'step', 'protocol_sha256'}
                    or cp['schema'] != 'jungle-large-data-checkpoint-v1' or cp['spec'] != spec
                    or cp['seed'] != seed or cp['condition'] != binding['condition']
                    or cp['step'] != step or cp['protocol_sha256'] != protocol_hash):
                raise ValueError('selected checkpoint binding differs')
            model.load_state_dict(cp['model'], strict=True)
            digest = state_digest(model)
            if digest != selection['selected_sha256']:
                raise ValueError('restored checkpoint state differs')
            document = json.loads((selected_dir / 'model.json').read_text())
            export_matches_checkpoint(document, cp, spec, binding)
            del document, cp
            for field in ('independent_forward_error', 'export_error'):
                value = selection[field]
                if not np.isfinite(value) or value < 0 or value > 1e-5:
                    raise ValueError('recorded forward verification failed')
            if set(selection['scores']) != {'natural', 'dev', 'restart'}:
                raise ValueError('selected metric domain inventory differs')
            independently_scored = {}
            for domain, domain_rows in rs.items():
                actual_score, p = saved(selected_dir / (domain + '-predictions.json.gz'),
                    domain_rows, decisions if domain != 'restart' else [])
                maximum = max(maximum, compare(actual_score, selection['scores'][domain],
                                              compact=domain != 'dev'))
                independently_scored[domain] = compact(actual_score)
                if domain in ('natural', 'dev'):
                    maximum = max(maximum, compare(actual_score, curve[CHECKPOINTS.index(step)]['scores'][domain],
                                                  compact=True))
                if domain == 'dev':
                    maximum = max(maximum, compare(actual_score, recomputed_dev[step]))
                    with gzip.open(directory / f'step{step}-dev.json.gz', 'rt') as stream:
                        checkpoint_p = np.asarray(json.load(stream)['probabilities'], dtype=np.float64)
                    if not np.array_equal(p, checkpoint_p):
                        raise ValueError('selected dev predictions differ from chosen checkpoint')
                if domain == 'restart':
                    indices = probe[cfg['conditions'][condition]]
                    probe_score = scores([domain_rows[i] for i in indices], p[indices], [])
                    # The probe and full pool were separate float32 forward batches.
                    # Keep saved-prediction arithmetic strict; allow only this
                    # cross-batch comparison a small floating-point tolerance.
                    probe_difference = compare(probe_score,
                        curve[CHECKPOINTS.index(step)]['scores']['restart_probe'],
                        compact=True, tolerance=1e-8)
                    maximum_probe_difference = max(maximum_probe_difference, probe_difference)
                    maximum = max(maximum, probe_difference)
                del p
            key = condition, seed, step
            if key not in exposures:
                exposures[key] = independent_exposure(schedule, exposure_rows, step)
            maximum = max(maximum, compare(exposures[key], selection['exposure']))
            # Identical scale/seed/budget choices must use identical sample prefixes
            # across every architecture, even when chosen steps differ.
            selected_exposures[architecture, condition, seed, budget] = exposures[key]
            restored.append({'condition': binding['condition'], 'seed': seed,
                'step': step, 'parameters': count, 'restored_sha256': digest})
            selected_records.append({'architecture': architecture, 'data_condition': condition,
                'seed': seed, 'budget': budget, 'selected_step': step, 'scores': independently_scored})
        if (trial['selections']['S']['selected_step'] == trial['selections']['L']['selected_step']
                and trial['selections']['S']['selected_sha256'] != trial['selections']['L']['selected_sha256']):
            raise ValueError('same-step short/long selected states differ')
        del model, recomputed_dev
        gc.collect()
    if prediction_count != 24 * len(CHECKPOINTS) + 48 * 3 or len(restored) != 48:
        raise ValueError('verified prediction/selection count differs')
    report = {'schema': 'jungle-large-data-saved-verification-v1',
        'training_result_sha256': sha256(result_path), 'protocol_sha256': protocol_hash,
        'verifier_sha256': sha256(Path(__file__)),
        'metric_utilities_sha256': sha256(Path(__file__).with_name('verify_capacity_restart.py')),
        'passed': True, 'trials_verified': 24, 'historical_trials_pinned': 12,
        'selections_verified': len(restored), 'prediction_files_recomputed': prediction_count,
        'files_hashed': checked_hashes, 'maximum_metric_difference': maximum,
        'maximum_probe_cross_batch_metric_difference': maximum_probe_difference,
        'saved_predictions_metric_tolerance': 1e-10, 'probe_forward_metric_tolerance': 1e-8,
        'optimization_steps_verified': 24 * 24576, 'sample_schedules_recreated': len(schedules),
        'nested_full_row_bytes_identical': True, 'curve_probes_sha256': sha256(probe_path),
        'checkpoints_restored': restored, 'selected_metrics': selected_records,
        'development_learning_curves': curve_records,
        'scope': 'all saved dev checkpoints and full selected predictions; unselected natural/probe metrics have arithmetic checks only',
        'native_teacher_labels_independently_reaudited': False,
        'recorded_forward_checks_reexecuted': False, 'confirmation_opened': False,
        'teacher_calls': 0, 'new_inference_calls': 0, 'new_training_steps': 0,
        'elapsed_seconds': time.perf_counter() - started}
    check_time()
    (folder / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default='configs/experiments/large-data-training-v1.json')
    parser.add_argument('--seconds', type=int, default=1800, help='saved-output verification wall budget')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1],
                        help='unchanged frozen training checkout to audit')
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('--seconds must be positive')
    report = run(args.root, args.protocol, args.seconds)
    print(json.dumps({k: v for k, v in report.items()
        if k not in ('checkpoints_restored', 'selected_metrics', 'development_learning_curves')}, indent=2))


if __name__ == '__main__':
    main()
