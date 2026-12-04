"""Source-bound production queue with durable verification/export checkpoints."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

from .development import sha256_file
from .label_production import (TASK_SCHEMA, enqueue_tasks, export_rows, immutable_jsonl,
                               jsonl, teacher_binding, verify_store, work)
from .label_store import LabelStore, canonical_json, request_key
from .label_transfer import checked_payload, digest, verify_transfer
from .supervision_study import committed_config


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + chr(10))
    os.replace(temporary, path)


def configuration(root, plan):
    cfg = committed_config(root, plan)
    if (cfg.get('schema') != 'jungle-cuda-label-transfer-plan-v1' or
            not 1 <= cfg['expected_rows'] <= 100000 or
            not 1 <= cfg['gate_labels'] <= cfg['expected_rows'] or
            not 1 <= cfg['batch_labels'] <= 4096 or not 30 <= cfg['segment_seconds'] <= 1800 or
            not 0 < cfg['total_teacher_seconds'] <= 57600):
        raise ValueError('unsupported transfer scope/budgets')
    return cfg


def binding(root, cfg):
    bundle = root / cfg['bundle']
    manifest, seal, mac = checked_payload(bundle)
    if manifest['rows'] != cfg['expected_rows']:
        raise ValueError('transfer row count differs from frozen run plan')
    _, spec = teacher_binding(root, cfg['teacher'])
    if spec.get('backend') != 'cuda' or spec.get('precision') != 'fp32' or spec['model_sha256'] != mac['model_sha256']:
        raise ValueError('production transfer requires the fixed CUDA FP32 model')
    return {'schema': 'jungle-label-transfer-binding-v1',
        'manifest_sha256': sha256_file(bundle / 'manifest.json'),
        'tasks_sha256': sha256_file(bundle / 'tasks.jsonl'),
        'seal_sha256': seal['sha256'], 'rows': manifest['rows'], 'plan_sha256': digest(cfg),
        'teacher_spec': spec}


def assert_binding(store, expected):
    row = store.connection.execute(
        "SELECT value FROM metadata WHERE key='transfer_binding'").fetchone()
    if row is None or row[0] != canonical_json(expected):
        raise ValueError('queue belongs to another transfer/plan/teacher')
    if (store.stats()['total'] != expected['rows'] or
            store.connection.execute('SELECT COUNT(*) FROM transfer_tasks').fetchone()[0] != expected['rows'] or
            store.connection.execute(
                "SELECT COUNT(*) FROM jobs WHERE role!='train' OR teacher_key!=?",
                (digest(expected['teacher_spec']),)).fetchone()[0]):
        raise ValueError('queue contains foreign/missing transfer tasks')


def prepare(root, plan):
    cfg = configuration(root, plan)
    bound = binding(root, cfg)
    bundle, db = root / cfg['bundle'], root / cfg['db']
    if db.exists():
        with LabelStore(db, readonly=True) as store:
            assert_binding(store, bound)
            if store.stats()['total'] != bound['rows']:
                raise ValueError('incomplete published transfer queue')
            return {'existing_queue': True, 'stats': store.stats(), 'binding': bound}
    receipt_path = bundle.parent / 'verification.json'
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else verify_transfer(bundle)
    if (not receipt.get('passed') or receipt['manifest_sha256'] != bound['manifest_sha256'] or
            receipt['tasks_sha256'] != bound['tasks_sha256'] or receipt['rows'] != bound['rows']):
        raise ValueError('transfer verification receipt changed')
    save(receipt_path, receipt)
    db.parent.mkdir(parents=True, exist_ok=True)
    temporary = db.with_name('.' + db.name + '-' + uuid.uuid4().hex)
    try:
        with LabelStore(temporary) as store:
            store.connection.execute('CREATE TABLE transfer_tasks (request_key TEXT PRIMARY KEY REFERENCES jobs(request_key), ordinal INTEGER UNIQUE NOT NULL, task_sha256 TEXT NOT NULL, export_batch TEXT)')
            store.connection.execute('CREATE TABLE transfer_exports (id TEXT PRIMARY KEY, file TEXT UNIQUE NOT NULL, sha256 TEXT NOT NULL, rows INTEGER NOT NULL)')
            store.connection.execute('INSERT INTO metadata VALUES(?,?)', ('transfer_binding', canonical_json(bound)))
            store.connection.execute('INSERT INTO metadata VALUES(?,?)', ('teacher_seconds_used', '0'))
            for index, task in enumerate(jsonl(bundle / 'tasks.jsonl')):
                item = enqueue_tasks(store, [task], bound['teacher_spec'])
                if item['new_jobs'] != 1:
                    raise ValueError('transfer contains repeated semantic requests')
                key = request_key(task['request'], bound['teacher_spec'])
                store.connection.execute('INSERT INTO transfer_tasks VALUES(?,?,?,NULL)', (key, index, digest(task)))
                if (index + 1) % 10000 == 0:
                    print('queued transfer rows:', index + 1, flush=True)
            if sha256_file(bundle / 'tasks.jsonl') != bound['tasks_sha256']:
                raise ValueError('transfer input changed while building the queue')
            if store.stats()['total'] != bound['rows']:
                raise ValueError('queued row count mismatch')
            if store.connection.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('transfer queue integrity failed')
            store.connection.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        os.link(temporary, db)
    finally:
        temporary.unlink(missing_ok=True)
        Path(str(temporary) + '-wal').unlink(missing_ok=True)
        Path(str(temporary) + '-shm').unlink(missing_ok=True)
    return {'prepared': True, 'rows': bound['rows'], 'binding': bound}


def verify_source_job(store, row):
    job = store.get(row['request_key'])
    if len(job['provenances']) != 1:
        raise ValueError('transfer request acquired foreign provenance')
    item = job['provenances'][0]
    proof = item['provenance']
    task = {'schema': TASK_SCHEMA, 'role': item['role'], 'group_id': item['group_id'],
        'request': job['request'], 'position': proof['position'], 'position_sha256': proof['position_sha256'],
        'provenance': {k:v for k,v in proof.items() if k not in ('position', 'position_sha256')}}
    if digest(task) != row['task_sha256']:
        raise ValueError('queued request/provenance changed from transfer input')


def checkpoint_exports(root, cfg, bound, store):
    exported = 0
    while True:
        selected = store.connection.execute(
            "SELECT t.* FROM transfer_tasks t JOIN jobs j USING(request_key) WHERE j.status='done' AND t.export_batch IS NULL ORDER BY ordinal LIMIT 1024").fetchall()
        if not selected:
            return exported
        keys = [r['request_key'] for r in selected]
        for row in selected:
            verify_source_job(store, row)
        verify_store(store, root, request_keys=keys, check_integrity=False)
        name = 'batch-' + uuid.uuid4().hex
        folder = root / cfg['exports']
        ordinals = {r['request_key']:r['ordinal'] for r in selected}
        rows = ({**row, 'transfer_manifest_sha256': bound['manifest_sha256'],
                 'transfer_ordinal': ordinals[row['request_key']]}
                for row in export_rows(store, request_keys=keys))
        proof = immutable_jsonl(folder / (name + '.jsonl'), rows)
        if proof['rows'] != len(keys):
            raise ValueError('transfer export count mismatch')
        with store._transaction():
            store.connection.execute('INSERT INTO transfer_exports VALUES(?,?,?,?)',
                (name, name + '.jsonl', proof['sha256'], proof['rows']))
            store.connection.executemany('UPDATE transfer_tasks SET export_batch=? WHERE request_key=? AND export_batch IS NULL',
                [(name,key) for key in keys])
        exported += len(keys)


def publish_manifest(root, cfg, bound, store):
    files = [dict(r) for r in store.connection.execute('SELECT * FROM transfer_exports ORDER BY id')]
    count = store.connection.execute('SELECT COUNT(*) FROM transfer_tasks WHERE export_batch IS NOT NULL').fetchone()[0]
    if count != sum(item['rows'] for item in files):
        raise ValueError('export registry count mismatch')
    result = {'schema': 'jungle-labeled-transfer-export-v1', 'binding': bound, 'rows': count,
        'expected_rows': bound['rows'], 'complete': count == bound['rows'], 'files': files,
        'notice': 'Exact source/group provenance retained; experiment manifest and training weights remain separate'}
    save(root / cfg['exports'] / 'manifest.json', result)
    return result


def verify_export_files(root, cfg, store):
    for item in store.connection.execute('SELECT file,sha256 FROM transfer_exports'):
        path = root / cfg['exports'] / item['file']
        if not path.is_file() or sha256_file(path) != item['sha256']:
            raise ValueError('published export missing or changed: ' + item['file'])


def storage_check(root, cfg):
    folder = (root / cfg['db']).parent
    directories = [folder, root / cfg['runs']]
    used = sum(p.stat().st_size for directory in directories for p in directory.rglob('*') if p.is_file())
    if used > cfg['max_artifact_bytes'] or shutil.disk_usage(folder).free < cfg['reserve_free_bytes']:
        raise ValueError('production artifact/free-space budget reached')
    return used


def recover_stale(path):
    if not path.exists():
        return
    pid = int(path.read_text().strip())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        path.unlink()
    else:
        raise ValueError('recorded worker/controller is still alive')


@contextmanager
def controller_lock(db, recover):
    lock = Path(str(db) + '.controller.lock')
    if recover:
        recover_stale(lock)
        recover_stale(Path(str(db) + '.worker.lock'))
    with lock.open('x') as stream:
        stream.write(str(os.getpid()) + chr(10))
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def status(root, plan):
    cfg = json.loads(Path(plan).read_text())
    with LabelStore(root / cfg['db'], readonly=True) as store:
        bound = json.loads(store.connection.execute(
            "SELECT value FROM metadata WHERE key='transfer_binding'").fetchone()[0])
        return {'stats': store.stats(), 'expected_rows': bound['rows'],
            'independently_verified_exported': store.connection.execute(
                'SELECT COUNT(*) FROM transfer_tasks WHERE export_batch IS NOT NULL').fetchone()[0],
            'teacher_seconds_used': float(store.connection.execute(
                "SELECT value FROM metadata WHERE key='teacher_seconds_used'").fetchone()[0]),
            'controller_lock': Path(str(root / cfg['db']) + '.controller.lock').exists(),
            'stop_requested': Path(str(root / cfg['db']) + '.STOP').exists()}


def run(root, plan, output, *, max_labels=None, recover_lock=False, clear_stop=False):
    cfg = configuration(root, plan)
    bound = binding(root, cfg)
    db, output = root / cfg['db'], Path(output)
    target = bound['rows'] if max_labels is None else max_labels
    if not 1 <= target <= bound['rows']:
        raise ValueError('run target exceeds bound transfer scope')
    output.mkdir(parents=True, exist_ok=False)
    stop = Path(str(db) + '.STOP')
    result = {'schema':'jungle-label-transfer-run-v1', 'started_utc':datetime.now(timezone.utc).isoformat(),
        'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        'binding':bound, 'target':target, 'status':'running', 'batches':[], 'training_performed':False}
    with controller_lock(db, recover_lock):
        if clear_stop:
            stop.unlink(missing_ok=True)
        try:
            with LabelStore(db) as store:
                assert_binding(store, bound)
                if store.connection.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                    raise ValueError('production database integrity failed')
                checkpoint_exports(root, cfg, bound, store)
                verify_export_files(root, cfg, store)
            while True:
                current = status(root, plan)
                result['progress'] = current
                save(output / 'result.json', result)
                if current['stats']['done'] >= target:
                    result['status'] = 'complete' if target == bound['rows'] else 'target_reached'
                    break
                if stop.exists():
                    result['status'] = 'requested_stop'
                    break
                if current['stats']['failed']:
                    result['status'] = 'failed_jobs_review_required'
                    break
                remaining = cfg['total_teacher_seconds'] - current['teacher_seconds_used']
                if remaining <= 0:
                    result['status'] = 'teacher_budget_reached'
                    break
                if current['stats']['pending'] == 0 and current['stats']['running']:
                    with LabelStore(db) as store:
                        store.recover_expired()
                    result['status'] = 'waiting_for_claim_lease_expiry'
                    save(output / 'result.json', result)
                    time.sleep(5)
                    result['status'] = 'running'
                    continue
                storage_check(root, cfg)
                seconds = min(cfg['segment_seconds'], remaining)
                count = min(cfg['batch_labels'], target - current['stats']['done'])
                if current['stats']['done'] < cfg['gate_labels']:
                    count = min(count, cfg['gate_labels'] - current['stats']['done'])
                # Reserve the full segment before starting. A killed process is charged conservatively.
                with LabelStore(db) as store:
                    store.connection.execute(
                        "UPDATE metadata SET value=? WHERE key='teacher_seconds_used'",
                        (str(current['teacher_seconds_used'] + seconds),))
                native = work(root, db, cfg['teacher'], max_labels=count, seconds=seconds,
                              output=output / ('worker-' + str(len(result['batches']) + 1)))
                with LabelStore(db) as store:
                    store.connection.execute(
                        "UPDATE metadata SET value=? WHERE key='teacher_seconds_used'",
                        (str(current['teacher_seconds_used'] + native['elapsed_seconds']),))
                    checkpoint_exports(root, cfg, bound, store)
                    publish_manifest(root, cfg, bound, store)
                result['batches'].append({k:native[k] for k in ('completed','teacher_calls','elapsed_seconds','errors')})
                result['progress'] = status(root, plan)
                save(output / 'result.json', result)
                print('production progress', canonical_json(result['progress']), flush=True)
                if native['errors']:
                    if (any(e['type'] == 'KeyboardInterrupt' or not e['retryable'] for e in native['errors']) or
                            not native['completed']):
                        result['status'] = 'interrupted_review_or_resume_required'
                        break
                elif not native['completed']:
                    result['status'] = 'waiting_for_claim_lease_expiry'
                    break
        except (Exception, KeyboardInterrupt) as exc:
            result['status'] = 'stopped_on_error'
            result['error'] = {'type':type(exc).__name__, 'message':str(exc)}
        finally:
            with LabelStore(db) as store:
                if result['status'] == 'complete':
                    verify_export_files(root, cfg, store)
                result['exports'] = publish_manifest(root, cfg, bound, store)
                result['progress'] = status(root, plan)
            save(output / 'result.json', result)
    result['progress'] = status(root, plan)
    save(output / 'result.json', result)
    return result
