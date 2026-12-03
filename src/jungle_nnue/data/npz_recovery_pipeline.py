"""Bounded, resumable orchestration of recovery and audited label production."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

from .label_production import (TASK_SCHEMA, enqueue_tasks, export_rows, immutable_jsonl, jsonl,
                               teacher_binding, verify_store, work)
from .label_store import LabelStore, request_key
from .npz_recovery import Registry, StorageBudget, prepare_tasks, scan, validate_task
from .recovery_isolation import build_protection


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


def bind_queue(store, registry, spec):
    """Reject foreign requests before reading any saved label probabilities."""
    seal = registry.get('sealed')['sha256']
    binding = store.connection.execute(
        "SELECT value FROM metadata WHERE key='npz_recovery_seal'").fetchone()
    if binding is not None and binding[0] != seal:
        raise ValueError('label queue belongs to another sealed dataset')
    rows = store.connection.execute('SELECT j.request_json,t.spec_json,p.provenance_json,p.group_id,p.role '
        'FROM jobs j JOIN teachers t USING(teacher_key) JOIN job_provenances jp USING(request_key) '
        'JOIN provenances p USING(provenance_key)')
    for row in rows:
        if json.loads(row[1]) != spec:
            raise ValueError('label queue contains another frozen teacher')
        proof = json.loads(row[2])
        task = {'schema': TASK_SCHEMA, 'request': json.loads(row[0]),
                'position': proof['position'], 'position_sha256': proof['position_sha256'],
                'group_id': row[3], 'role': row[4],
                'provenance': {k: v for k, v in proof.items() if k not in ('position', 'position_sha256')}}
        validate_task(registry, task)
    store.connection.execute('INSERT OR IGNORE INTO metadata VALUES(?,?)', ('npz_recovery_seal', seal))


def execute(root, cfg, archive, db, labels_db, teacher, output, *, label_target=2000,
            scan_seconds=14400, teacher_seconds=7200):
    """Continue an existing scanner, then score only globally sealed TRAIN."""
    root, db, output = Path(root), Path(db).resolve(), Path(output).resolve()
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True).strip():
        raise ValueError('run the pipeline from a committed clean tree')
    if not 0 < label_target <= 100000 or scan_seconds <= 0 or teacher_seconds <= 0:
        raise ValueError('positive budgets and label_target in 1..100000 required')
    output.mkdir(parents=True, exist_ok=False)
    db.parent.mkdir(parents=True, exist_ok=True)
    lock = Path(str(db) + '.pipeline.lock')
    with lock.open('x') as stream:
        stream.write(str(os.getpid()) + '\n')
    started = time.monotonic()
    deadline = started + scan_seconds
    result = {'schema': 'jungle-npz-recovery-pipeline-run-v1', 'started_utc': datetime.now(timezone.utc).isoformat(),
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'scan_seconds_budget': scan_seconds, 'teacher_seconds_budget': teacher_seconds,
        'label_target': label_target, 'status': 'running', 'stages': [], 'training_performed': False}

    def record(stage, value):
        result['stage'] = stage
        result['stages'].append({'stage': stage, 'result': value})
        save(output / 'result.json', result)
        print(stage, json.dumps(value, ensure_ascii=False), flush=True)

    def stop_requested():
        return (output / 'STOP').exists()

    try:
        if not db.exists():
            protection = build_protection(root, cfg['protection'])
            # Initialization publishes only a fully committed database.
            temporary = db.with_name('.' + db.name + '-' + uuid.uuid4().hex + '-pipeline-initializing')
            try:
                with Registry(temporary) as registry:
                    registry.initialize(root, cfg, archive, protection)
                os.link(temporary, db)
            finally:
                temporary.unlink(missing_ok=True)
                Path(str(temporary) + '-journal').unlink(missing_ok=True)
        last_wait_report = 0
        while Path(str(db) + '.scan.lock').exists():
            if stop_requested() or time.monotonic() >= deadline:
                result['status'] = 'stopped_before_scan'
                return result
            if time.monotonic() - last_wait_report >= 30:
                with Registry(db, True) as registry:
                    record('waiting_for_active_scanner', registry.status())
                last_wait_report = time.monotonic()
            time.sleep(5)
        with Registry(db) as registry:
            registry.validate(root, cfg, archive)
            while registry.status()['members_done'] < registry.status()['members_total']:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or stop_requested():
                    result['status'] = 'scan_budget_or_requested_stop'
                    record('scan_pending', registry.status())
                    return result
                with (output / 'scan.jsonl').open('a') as log, redirect_stdout(log):
                    state = scan(registry, root, cfg, archive, seconds=min(300, remaining))
                record('scan', state)
                if state['stop_reason'].startswith('storage_budget'):
                    result['status'] = state['stop_reason']
                    return result
            if stop_requested():
                result['status'] = 'requested_stop_before_seal'
                return result
            registry.validate(root, cfg, archive)
            record('seal', registry.seal())
            gate = min(64, label_target)
            files = {}
            for name, count in (('gate', gate), ('target', label_target)):
                path = output / ('tasks-' + name + '.jsonl')
                with registry.transaction():
                    proof = immutable_jsonl(path, prepare_tasks(registry, archive, cfg, limit=count))
                    registry.check_storage()
                record('prepare_' + name, {**proof, 'selection': registry.selection_progress})
                files[name] = path
            result['effective_label_target'] = result['stages'][-1]['result']['rows']
            if result['effective_label_target'] == 0:
                result['status'] = 'no_eligible_candidates'
                result['registry'] = registry.status()
                return result
            _, spec = teacher_binding(root, teacher)
            with LabelStore(labels_db) as store:
                bind_queue(store, registry, spec)
                gate_tasks = list(jsonl(files['gate']))
                for task in gate_tasks:
                    validate_task(registry, task)
                record('enqueue_gate', enqueue_tasks(store, gate_tasks, spec))
            label_started = time.monotonic()
            label_deadline = label_started + teacher_seconds
            gate_batch = 0
            while True:
                with LabelStore(labels_db, readonly=True) as store:
                    needed = sum(store.get(request_key(task['request'], spec))['status'] != 'done' for task in gate_tasks)
                if not needed:
                    break
                remaining = label_deadline - time.monotonic()
                if remaining <= 0 or stop_requested():
                    result['status'] = 'teacher_gate_budget_or_requested_stop'
                    return result
                gate_batch += 1
                native = work(root, labels_db, teacher, max_labels=needed,
                              seconds=min(300, remaining), output=output / ('teacher-gate-' + str(gate_batch)))
                record('teacher_gate', native)
                if native['errors'] and (not all(e.get('retryable') for e in native['errors']) or not native['completed']):
                    result['status'] = 'teacher_gate_failed'
                    return result
            with LabelStore(labels_db, readonly=True) as store:
                record('verify_gate', verify_store(store, root))
            with LabelStore(labels_db) as store:
                tasks = list(jsonl(files['target']))
                for task in tasks:
                    validate_task(registry, task)
                record('enqueue_target', enqueue_tasks(store, tasks, spec))
            batch = 0
            while True:
                with LabelStore(labels_db, readonly=True) as store:
                    status = store.stats()
                if status['pending'] == 0:
                    result['status'] = 'complete' if status['failed'] == 0 else 'failed_jobs_remain'
                    break
                remaining = label_deadline - time.monotonic()
                if remaining <= 0 or stop_requested():
                    result['status'] = 'teacher_budget_or_requested_stop'
                    break
                batch += 1
                native = work(root, labels_db, teacher, max_labels=status['pending'],
                              seconds=min(300, remaining), output=output / ('teacher-' + str(batch)))
                record('teacher', native)
                if native['errors'] and (not all(e.get('retryable') for e in native['errors']) or not native['completed']):
                    # Deadline/transport interruptions remain resumable, but an
                    # automatic retry must not hide an unresolved correctness error.
                    result['status'] = 'teacher_interrupted_review_required'
                    break
            with LabelStore(labels_db, readonly=True) as store:
                verified = verify_store(store, root)
                record('verify_labels', verified)
                record('export', immutable_jsonl(output / 'train-labeled.jsonl', export_rows(store)))
                result['label_stats'] = store.stats()
            result['registry'] = registry.status()
    except (Exception, KeyboardInterrupt) as exc:
        result['status'] = 'stopped_on_error'
        result['error'] = {'type': type(exc).__name__, 'message': str(exc)}
    finally:
        result['elapsed_seconds'] = time.monotonic() - started
        result['teacher_calls'] = sum(s['result'].get('teacher_calls', 0) for s in result['stages'])
        save(output / 'result.json', result)
        lock.unlink(missing_ok=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/data/npz-recovery-v1.json')
    parser.add_argument('--archive', default='../references/research/datasets/katago-animalchess-2025/selfplay.zip')
    parser.add_argument('--db', default='artifacts/data/npz-recovery/v1/registry.sqlite3')
    parser.add_argument('--labels-db', default='artifacts/data/npz-recovery/v1/labels.sqlite3')
    parser.add_argument('--teacher', default='configs/experiments/teacher-v2-v1.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--label-target', type=int, default=2000)
    parser.add_argument('--scan-seconds', type=float, default=14400)
    parser.add_argument('--teacher-seconds', type=float, default=7200)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    os.chdir(root)
    result = execute(root, json.loads(Path(args.config).read_text()), args.archive, args.db,
                     args.labels_db, args.teacher, args.output, label_target=args.label_target,
                     scan_seconds=args.scan_seconds, teacher_seconds=args.teacher_seconds)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
