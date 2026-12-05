"""Bounded CUDA fixture re-scoring, durable resume, and saved-output comparison."""
import json
from pathlib import Path
import statistics

from .development import sha256_file
from .label_dev_bundle import verify_bundle
from .label_production import (enqueue_tasks, export_rows, immutable_jsonl, jsonl,
                               teacher_binding, verify_store, work)
from .label_store import LabelStore, canonical_json, request_key
from .supervision_study import committed_config
from ..engine.teacher import write_json
from ..engine.teacher_v2 import batch


def bind_development(store, bundle, spec):
    identity = canonical_json({'purpose': 'completed-TRAIN-development-fixtures',
        'manifest_sha256': sha256_file(bundle / 'manifest.json'), 'teacher_spec': spec})
    previous = store.connection.execute(
        "SELECT value FROM metadata WHERE key='cuda_development_bundle'").fetchone()
    if previous is None:
        if store.stats()['total']:
            raise ValueError('refusing a non-development label database')
        store.connection.execute('INSERT INTO metadata VALUES(?,?)', ('cuda_development_bundle', identity))
    elif previous[0] != identity:
        raise ValueError('development database belongs to another bundle/teacher')
    return identity


def inspect(root, bundle, protocol, name):
    verified = verify_bundle(bundle)
    cfg = json.loads(Path(protocol).read_text())
    requests = list(jsonl(Path(bundle) / 'fixtures/mac-transport-requests.jsonl'))
    result, _ = batch(root, cfg, name, requests, seconds=30, gpu=False)
    return {**result, 'bundle': verified, 'teacher_calls': 0, 'development_only': True}


def compare(root, bundle, protocol, db, output):
    bundle, protocol, output = Path(bundle), Path(protocol), Path(output)
    verified = verify_bundle(bundle)
    _, spec = teacher_binding(root, protocol.resolve().relative_to(root).as_posix())
    tasks = list(jsonl(bundle / 'fixtures/tasks.jsonl'))
    baseline = list(jsonl(bundle / 'fixtures/mac-baseline-labels.jsonl'))
    mac_raw = list(jsonl(bundle / 'fixtures/mac-transport-responses.jsonl'))
    pairs = []
    with LabelStore(db, readonly=True) as store:
        identity = canonical_json({'purpose': 'completed-TRAIN-development-fixtures',
            'manifest_sha256': verified['manifest_sha256'], 'teacher_spec': spec})
        marker = store.connection.execute(
            "SELECT value FROM metadata WHERE key='cuda_development_bundle'").fetchone()
        if marker is None or marker[0] != identity:
            raise ValueError('only the bound CUDA development database may be compared')
        audit = verify_store(store, root)
        allowed = {request_key(t['request'], spec) for t in tasks}
        keys = {r[0] for r in store.connection.execute('SELECT request_key FROM jobs')}
        if not keys <= allowed:
            raise ValueError('development database contains non-fixture jobs')
        for task, mac, original in zip(tasks, baseline, mac_raw):
            key = request_key(task['request'], spec)
            job = store.get(key)
            if job is None or job['status'] != 'done':
                continue
            completion = job['completion']
            raw = completion['raw_response']
            raw = json.loads(raw) if isinstance(raw, str) else raw
            target = completion['target_wld']
            old = mac['target_wld']
            neural = raw['neural_system']['side_wld']
            mac_neural = original['neural_system']['side_wld']
            pairs.append({'candidate_id': mac['candidate_id'], 'group_id': task['group_id'],
                'mac_wld': old, 'cuda_wld': target,
                'root_max_absolute_difference': max(abs(a-b) for a, b in zip(old, target)),
                'root_l1_difference': sum(abs(a-b) for a, b in zip(old, target)),
                'neural_max_absolute_difference': max(abs(a-b) for a, b in zip(neural, mac_neural)),
                'same_main_class': max(range(3), key=old.__getitem__) == max(range(3), key=target.__getitem__),
                'mac_compute_seconds': original['neural_seconds'] + original['search_stages'][0]['seconds'],
                'cuda_compute_seconds': raw['neural_seconds'] + raw['search_stages'][0]['seconds']})
        stats = store.stats()
    result = {'schema': 'jungle-cuda-label-dev-comparison-v1', 'bundle': verified,
        'teacher_spec': spec, 'verified_labels': audit['verified_labels'], 'stats': stats,
        'compared_rows': len(pairs), 'pairs': pairs, 'development_only': True,
        'new_production_labels': 0, 'training_performed': False, 'teacher_calls': 0}
    if pairs:
        result.update(root_max_absolute_difference=max(p['root_max_absolute_difference'] for p in pairs),
            root_mean_l1_difference=statistics.mean(p['root_l1_difference'] for p in pairs),
            neural_max_absolute_difference=max(p['neural_max_absolute_difference'] for p in pairs),
            main_class_disagreements=sum(not p['same_main_class'] for p in pairs),
            mac_compute_seconds=sum(p['mac_compute_seconds'] for p in pairs),
            cuda_compute_seconds=sum(p['cuda_compute_seconds'] for p in pairs))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return result


def run(root, bundle, protocol, db, output, *, limit=64, seconds=900):
    root, bundle, protocol, db, output = map(lambda p: Path(p).resolve(), (root, bundle, protocol, db, output))
    committed_config(root, protocol)
    if type(limit) is not int or not 1 <= limit <= 64 or not 0 < seconds <= 900:
        raise ValueError('development run permits 1..64 completed fixtures and at most 900 seconds')
    checked = verify_bundle(bundle)
    if limit > checked['rows']:
        raise ValueError('fixture limit exceeds bundle row count')
    relative = protocol.relative_to(root).as_posix()
    _, spec = teacher_binding(root, relative)
    if spec.get('backend') != 'cuda' or spec.get('precision') != 'fp32':
        raise ValueError('development run requires independently identified CUDA FP32 teacher')
    tasks = list(jsonl(bundle / 'fixtures/tasks.jsonl'))[:limit]
    output.mkdir(parents=True, exist_ok=False)
    with LabelStore(db) as store:
        bind_development(store, bundle, spec)
        queued = enqueue_tasks(store, tasks, spec)
    native = work(root, db, relative, max_labels=limit, seconds=seconds, output=output / 'teacher')
    comparison = compare(root, bundle, protocol, db, output / 'comparison.json')
    with LabelStore(db, readonly=True) as store:
        def rows():
            for row in export_rows(store):
                yield {**row, 'development_only': True,
                       'export_notice': 'Completed fixture re-score; do not add to production or count as new data'}
        exported = immutable_jsonl(output / 'cuda-development-labels.jsonl', rows())
        complete = all(store.get(request_key(t['request'], spec))['status'] == 'done' for t in tasks)
    result = {'schema': 'jungle-cuda-label-dev-run-v1', 'complete': complete and not native['errors'],
        'bundle': checked, 'enqueue': queued, 'native': native, 'export': exported,
        'comparison': {k: v for k, v in comparison.items() if k != 'pairs'},
        'development_only': True, 'new_production_labels': 0, 'training_performed': False}
    write_json(output / 'result.json', result)
    return result
