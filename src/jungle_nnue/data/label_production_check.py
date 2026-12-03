"""Frozen small acceptance check; no model training or protected labels."""
import json
from pathlib import Path
import time

from .development import sha256_file
from .label_production import (teacher_binding, prepare_package, checked_task, reuse_bundle,
    enqueue_tasks, work, verify_store, export_rows, immutable_jsonl)
from .label_store import LabelStore
from .supervision_study import committed_config, provenance


def run(root, protocol):
    cfg = committed_config(root, protocol)
    for name, item in cfg['inputs'].items():
        if sha256_file(root / item['path']) != item['sha256']:
            raise ValueError('frozen check input changed: ' + name)
    output = root / cfg['output']
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    spec = teacher_binding(root, cfg['inputs']['teacher_protocol']['path'])[1]
    tasks = list(prepare_package(root / cfg['inputs']['package']['path'],
                                cfg['inputs']['package']['sha256'], limit=cfg['reuse_rows'], anchors_only=True,
                                mode=cfg['reuse_mode']))
    # Read only the first selected TRAIN responses; never traverse old dev/confirmation.
    bundle_items = []
    with (root / cfg['inputs']['transport_requests']['path']).open() as requests, \
         (root / cfg['inputs']['transport_responses']['path']).open() as responses:
        for task in tasks:
            req_text, raw_text = requests.readline(), responses.readline()
            req = json.loads(req_text)
            if req != task['request']:
                raise ValueError('selected old TRAIN transport does not match package prefix')
            bundle_items.append({'task': task, 'raw_response': raw_text, 'source_evidence': {
                'request_file': cfg['inputs']['transport_requests'],
                'response_file': cfg['inputs']['transport_responses'],
                'teacher_protocol': cfg['inputs']['teacher_protocol'], 'build_sha256': spec['build_sha256']}})
    bundle = {'schema': 'jungle-label-reuse-bundle-v1', 'teacher_spec': spec, 'items': bundle_items}
    (output / 'reuse-bundle.json').write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + chr(10))
    db = output / 'labels.sqlite3'
    with LabelStore(db) as store:
        reuse = reuse_bundle(store, bundle, spec)
        reuse_again = reuse_bundle(store, bundle, spec)
        new_tasks = [{**task, 'request': {**task['request'], 'visits': cfg['native_visits']}} for task in tasks]
        for task in new_tasks:
            checked_task(task)
        enqueue = enqueue_tasks(store, new_tasks, spec)
        duplicate = enqueue_tasks(store, new_tasks, spec)
    immutable_jsonl(output / 'tasks.jsonl', new_tasks)
    runs = []
    for name, maximum in [('first', 1), ('resume', len(tasks) - 1), ('already-done', len(tasks))]:
        remaining = cfg['limits']['seconds'] - (time.perf_counter() - started)
        if remaining <= 0:
            raise TimeoutError('acceptance check cumulative deadline')
        result = work(root, db, cfg['inputs']['teacher_protocol']['path'], max_labels=maximum,
                      seconds=remaining, output=output / name)
        runs.append(result)
        if result['errors']:
            raise ValueError('native production failed; inspect preserved result and queue')
    with LabelStore(db, readonly=True) as store:
        verified = verify_store(store, root)
        export64 = immutable_jsonl(output / 'train-v64.jsonl', export_rows(store, 64, cfg['reuse_mode']))
        export32 = immutable_jsonl(output / 'train-v32.jsonl', export_rows(store, cfg['native_visits'], cfg['reuse_mode']))
        stats = store.stats()
    calls = sum(r['teacher_calls'] for r in runs)
    used = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    expected = len(tasks)
    passed = (reuse['reused'] == expected and reuse_again['already_done'] == expected and
              enqueue['new_jobs'] == expected and duplicate['existing_jobs'] == expected and
              calls == expected and runs[-1]['teacher_calls'] == 0 and
              stats['done'] == 2 * expected and stats['pending'] == 0 and stats['failed'] == 0 and
              used <= cfg['limits']['artifact_bytes'])
    result = {**provenance(root, protocol), 'schema': 'jungle-label-production-check-v1', 'passed': passed,
              'teacher_spec': spec, 'reuse': reuse, 'repeat_reuse': reuse_again,
              'enqueue': enqueue, 'repeat_enqueue': duplicate, 'teacher_calls': calls,
              'runs': [{k: r[k] for k in ('completed', 'teacher_calls', 'elapsed_seconds', 'errors')} for r in runs],
              'verification': verified, 'stats': stats, 'exports': [export64, export32],
              'artifact_bytes': used, 'elapsed_seconds': time.perf_counter() - started,
              'training_performed': False, 'confirmation_read': False,
              'scope': 'plumbing and durable label reuse; visits32 is not a new training recipe'}
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + chr(10))
    return result
