"""Finalize a completed confirmation from bound saved bytes, without inference."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from .data.development import sha256_file
from .data.search_leaf_labels import selected_candidates
from .data.supervision_study import committed_config, provenance
from .engine.teacher import write_json
from .leaf_transfer_confirmation import (RESULT_SCHEMA, _bound, _jsonl, _path, _size,
    _teacher_binding, bound_inputs, comparisons, confirmed_rows, score)


def saved_predictions(path, rows):
    with gzip.open(path, 'rt') as stream:
        saved = json.load(stream)
    if saved['ids'] != [r['id'] for r in rows]:
        raise ValueError('saved confirmation row membership changed')
    p = np.asarray(saved['probabilities'], dtype=np.float64)
    if p.shape != (len(rows), 3):
        raise ValueError('saved confirmation prediction shape changed')
    for i, row in enumerate(rows):
        if row['terminal'] and p[i].tolist() != row['target_wld']:
            raise ValueError('saved terminal prediction changed')
    return p


def inventory(freeze, items, output):
    expected = [(m['condition'], m['seed']) for m in freeze['models']]
    if [(m['condition'], m['seed']) for m in items] != expected:
        raise ValueError('all fifteen saved predictions must remain in frozen order')
    names = [m['condition'] + '-seed' + str(m['seed']) + '.json.gz' for m in items]
    if sorted(p.name for p in (output / 'predictions').glob('*')) != sorted(names):
        raise ValueError('saved prediction file inventory differs')
    return expected


def run(root, protocol):
    root = Path(root); protocol = Path(protocol)
    if not protocol.is_absolute():
        protocol = root / protocol
    recovery = committed_config(root, protocol)
    if (recovery['schema'] != 'jungle-search-leaf-confirmation-recovery-v1'
            or not 0 < recovery['limits']['seconds'] <= 180):
        raise ValueError('recovery schema differs')
    for item in recovery['inputs'].values():
        _bound(root, item)
    original_protocol = _bound(root, recovery['inputs']['protocol'])
    cfg = committed_config(root, original_protocol); freeze = bound_inputs(root, cfg)
    output = _path(root, cfg['output'])
    if not output.exists() or (output / 'result.json').exists() or (output / 'verification.json').exists():
        raise ValueError('recover only an already opened, unfinished confirmation result')
    expected_paths = {'opening': 'opening.json', 'rows': 'rows.jsonl', 'decisions': 'decisions.json',
        'responses': 'compact-responses.json', 'identities': 'request-identities.json',
        'reuse': 'cache-reuse.json', 'requests': 'transport/requests.jsonl',
        'raw_responses': 'transport/responses.jsonl', 'completions': 'prefix-audit-completions.json'}
    for name, relative in expected_paths.items():
        if _bound(root, recovery['inputs'][name]).resolve() != (output / relative).resolve():
            raise ValueError('recovery must preserve the original output path: ' + name)
    source = 'src/jungle_nnue/leaf_transfer_confirmation.py'
    original_code = subprocess.check_output(['git', 'show', recovery['original_run_commit'] + ':' + source], cwd=root)
    old_count = b'sum(max(p[i, :2]) >= .9 for i in wrong)'
    if original_code.replace(old_count, b'int(' + old_count + b')') != (root / source).read_bytes():
        raise ValueError('original confirmation code differs beyond the scalar JSON fix')
    opening = json.loads(_bound(root, recovery['inputs']['opening']).read_text())
    if (opening['freeze_sha256'] != cfg['inputs']['freeze']['sha256']
            or opening['protocol_sha256'] != sha256_file(original_protocol)):
        raise ValueError('original opening identity differs')
    inventory(freeze, recovery['predictions'], output)
    for item in recovery['predictions']:
        expected = output / 'predictions' / (item['condition'] + '-seed' + str(item['seed']) + '.json.gz')
        if _bound(root, item).resolve() != expected.resolve():
            raise ValueError('saved prediction path differs')
    console = _bound(root, recovery['inputs']['console']).read_text()
    expected_lines = ['confirmation model ' + m['condition'] + ' ' + str(m['seed']) for m in freeze['models']]
    if ([line for line in console.splitlines() if line.startswith('confirmation model ')] != expected_lines
            or 'TypeError: Object of type int64 is not JSON serializable' not in console):
        raise ValueError('recovery requires completed original forwards and the recorded JSON failure')
    start = time.perf_counter(); deadline = start + recovery['limits']['seconds']
    package = json.loads(_bound(root, cfg['inputs']['package']).read_text())
    candidates = selected_candidates(package, confirmation=True)
    responses = json.loads(_bound(root, recovery['inputs']['responses']).read_text())
    identities = json.loads(_bound(root, recovery['inputs']['identities']).read_text())
    rows, decisions = confirmed_rows(package, candidates, responses, identities)
    row_path = _bound(root, recovery['inputs']['rows'])
    if rows != _jsonl(row_path) or decisions != json.loads(_bound(root, recovery['inputs']['decisions']).read_text()):
        raise ValueError('saved confirmation labels, weights or decisions differ')
    _, teacher_binding = _teacher_binding(root, cfg)
    reuse = json.loads(_bound(root, recovery['inputs']['reuse']).read_text())
    requests = _jsonl(_bound(root, recovery['inputs']['requests']))
    raw = _jsonl(_bound(root, recovery['inputs']['raw_responses']))
    if len(requests) != len(raw):
        raise ValueError('saved teacher transport length differs')
    trials = []
    for model, item in zip(freeze['models'], recovery['predictions']):
        if time.perf_counter() >= deadline:
            raise TimeoutError('saved-result recovery deadline')
        p = saved_predictions(_bound(root, item), rows)
        trials.append({'condition': model['condition'], 'seed': model['seed'],
            'selected_epoch': model['selected_epoch'], 'selected_step': model['selected_step'],
            'model_sha256': model['sha256'], 'checkpoint_sha256': model['checkpoint_sha256'],
            'independent_forward_error': None,
            'original_forward_check': {'passed_by_original_control_flow_and_log': True,
                'tolerance': 1e-5, 'maximum_not_saved_before_summary_failure': True},
            'predictions': {'path': item['path'], 'sha256': item['sha256']}, **score(rows, p, decisions)})
    opening_ns = _bound(root, recovery['inputs']['opening']).stat().st_mtime_ns
    teacher_upper = (_bound(root, recovery['inputs']['responses']).stat().st_mtime_ns - opening_ns) / 1e9
    original_wall = (_bound(root, recovery['inputs']['console']).stat().st_mtime_ns - opening_ns) / 1e9
    if not 0 < teacher_upper <= cfg['limits']['teacher_seconds'] or not 0 < original_wall <= cfg['limits']['seconds']:
        raise ValueError('observed original wall timing exceeds the frozen budget')
    note = {'protocol_sha256': sha256_file(protocol), 'original_run_commit': recovery['original_run_commit'],
        'original_confirmation_source_sha256': hashlib.sha256(original_code).hexdigest(),
        'confirmation_source_change': 'native integer JSON cast only; numerical values and forward code unchanged',
        'inputs': recovery['inputs'], 'prediction_bindings': recovery['predictions'],
        'original_wall_seconds': original_wall, 'teacher_wall_seconds_upper_bound': teacher_upper,
        'timing_scope': 'original failed console and saved file mtimes; original monotonic summary was lost',
        'teacher_calls_repeated': 0, 'model_forward_repeated': False, 'optimization_steps': 0}
    write_json(output / 'recovery.json', note)
    result = {**provenance(root, original_protocol), 'schema': RESULT_SCHEMA,
        'freeze_sha256': cfg['inputs']['freeze']['sha256'], 'trials': trials,
        'comparisons': comparisons(trials, cfg['conditions']),
        'rows_binding': {'path': row_path.relative_to(root).as_posix(), 'sha256': sha256_file(row_path),
                         'bytes': row_path.stat().st_size, 'rows': len(rows)},
        'rows': len(rows), 'components': len({r['group_id'] for r in rows}),
        'terminal_rows_exact_not_statically_predicted': sum(r['terminal'] for r in rows),
        'direct_teacher_calls': len(requests), 'cache_unique_reuses': len(reuse['keys']),
        'within_confirmation_request_reuses': len(candidates) - len(responses),
        'teacher_seconds': teacher_upper, 'teacher_binding': teacher_binding,
        'confirmation_opened': True, 'model_or_data_selection_performed': False,
        'optimization_steps': 0, 'recovery': note,
        'elapsed_seconds': original_wall + time.perf_counter() - start}
    result['code_sha256'].update({p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted((root / 'src/jungle_nnue/pikafish_transfer').glob('*.py'))})
    result['files_sha256'] = {p.relative_to(output).as_posix(): sha256_file(p)
        for p in sorted(output.rglob('*')) if p.is_file()}
    result['artifact_bytes'] = _size(output, cfg['limits']['artifact_bytes'])
    write_json(output / 'result.json', result)
    return {'passed': True, 'trials': len(trials), 'recovery_seconds': time.perf_counter() - start,
            'teacher_calls_repeated': 0, 'model_forward_repeated': False}
