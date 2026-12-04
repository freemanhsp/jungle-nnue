"""TRAIN-only complete-state preparation, durable labeling and audited exports."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

from .development import sha256_file
from .label_store import LabelStore, canonical_json, request_key
from .standard_dataset import request as standard_request
from .standard_teacher import assets
from .teacher_pv_prefix import audited_copy
from .teacher_session import TeacherSession
from ..engine.context import observation
from ..engine.game import Game, position_hash
from ..engine.rules import Position, adjudicate
from ..engine.teacher import checked_request
from ..engine.teacher_v2 import audit, label
from ..engine.verification import independent_outcome, independent_play

TASK_SCHEMA = 'jungle-label-task-v1'


def jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def immutable_jsonl(path, rows):
    """Publish a complete file atomically, rejecting any existing destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.' + uuid.uuid4().hex + '.part')
    count = 0
    try:
        with part.open('x', encoding='utf-8') as stream:
            for row in rows:
                stream.write(canonical_json(row) + '\n')
                count += 1
            stream.flush()
            os.fsync(stream.fileno())
        os.link(part, path)
    finally:
        part.unlink(missing_ok=True)
    return {'path': str(path), 'sha256': sha256_file(path), 'bytes': path.stat().st_size, 'rows': count}


def teacher_binding(root, protocol):
    path = root / protocol
    cfg = json.loads(path.read_text())
    # Input cases belong to historical experiments, not this production queue.
    cfg = {**cfg, 'inputs': {}}
    manifest, _ = assets(root, cfg)
    build_path = root / cfg['output'] / 'build.json'
    built = json.loads(build_path.read_text())
    if built['protocol_sha256'] != sha256_file(path):
        raise ValueError('teacher protocol differs from frozen build')
    for file, expected in built['code_sha256'].items():
        if sha256_file(root / file) != expected:
            raise ValueError('teacher code changed: ' + file)
    if sha256_file(root / built['binary']) != built['binary_sha256']:
        raise ValueError('teacher binary changed')
    spec = {'schema': 'jungle-standard-teacher-spec-v1', 'protocol_path': str(protocol),
            'protocol_sha256': sha256_file(path), 'build_sha256': sha256_file(build_path),
            'binary_sha256': built['binary_sha256'], 'model_sha256': manifest['model_sha256'],
            'tuner_sha256': manifest['tuner_sha256'], 'source_revision': cfg['source']['revision'],
            'target': 'source-root-search-wld-stm', 'order': ['W', 'L', 'D'],
            'rules': 'scoring0-DRAW-NONE-400-200',
            'pv_auditor_sha256': sha256_file(root / 'src/jungle_nnue/data/teacher_pv_prefix.py')}
    if cfg.get('backend') == 'cuda':
        spec.update(backend='cuda', precision='fp32', device_index=built['device_index'],
                    cuda_architectures=built['cuda_architectures'],
                    nvcc_version=built['nvcc_version'], cudnn_version=built['cudnn_version'],
                    cudnn_library_sha256=built['cudnn_library_sha256'])
    return cfg, spec


def checked_task(task):
    if task.get('schema') != TASK_SCHEMA or task.get('role') != 'train':
        raise ValueError('production importer accepts explicit TRAIN tasks only')
    req = task['request']
    if req.get('mode') not in ('root', 'recommend'):
        raise ValueError('only root or original two-stage recommendation requests are accepted')
    game = checked_request({k: v for k, v in req.items() if k != 'mode'})
    state = req['initial']
    for move in req['moves']:
        state = independent_play(state, move)
    if game.position.to_dict() != state or state != task['position']:
        raise ValueError('complete history differs from declared position')
    if position_hash(game.position) != task['position_sha256']:
        raise ValueError('declared position hash differs')
    if task['provenance'].get('original_role', 'train') != 'train':
        raise ValueError('protected historical role cannot be relabeled TRAIN')
    return game.position


def prepare_package(path, expected_sha256, *, visits=64, limit=0, anchors_only=False, mode='root'):
    path = Path(path)
    if sha256_file(path) != expected_sha256:
        raise ValueError('source package SHA256 mismatch')
    package = json.loads(path.read_text())
    if package['schema'] != 'jungle-standard-dataset-candidates-v1':
        raise ValueError('expected standard complete-game candidate package')
    episodes = {e['id']: e for e in package['games']}
    assignments = package['split_plan']['assignments']
    checked_games = set()
    count = 0
    for c in package['candidates']:
        if anchors_only and c['kind'] != 'anchor':
            continue
        assignment = assignments.get(c['episode_id'], {})
        if assignment.get('role') != 'train':
            continue
        episode = episodes[c['episode_id']]
        if c['episode_id'] not in checked_games:
            Game.replay(episode['log'])
            checked_games.add(c['episode_id'])
        task = {'schema': TASK_SCHEMA, 'role': 'train', 'group_id': assignment['group_id'],
                'request': standard_request(c, episode, mode, visits),
                'position': c['position'], 'position_sha256': position_hash(Position.from_dict(c['position'])),
                'provenance': {'source': 'standard-package:' + expected_sha256, 'source_game_id': c['episode_id'],
                    'candidate_id': c['id'], 'original_role': 'train', 'package_sha256': expected_sha256,
                    'history_origin': 'complete-verified-game', 'sample_kind': c['kind'],
                    'parent_id': c['parent_id'], 'move': c['move']}}
        checked_task(task)
        yield task
        count += 1
        if limit and count >= limit:
            return


def enqueue_tasks(store, tasks, spec):
    counts = {'rows': 0, 'new_jobs': 0, 'existing_jobs': 0}
    for task in tasks:
        checked_task(task)
        evidence = {**task['provenance'], 'position': task['position'], 'position_sha256': task['position_sha256']}
        item = store.enqueue(task['request'], spec, evidence, role='train', group_id=task['group_id'])
        counts['rows'] += 1
        counts['new_jobs' if item['created'] else 'existing_jobs'] += 1
    return counts


def audit_saved(req, raw):
    serialized = raw if isinstance(raw, str) else canonical_json(raw)
    raw = json.loads(raw) if isinstance(raw, str) else raw
    changes = []
    try:
        evidence = audit(req, raw, independent=True)
        effective = raw
    except ValueError as exc:
        if str(exc) != 'immobile source requires immediate surrender':
            raise
        effective, changes, evidence = audited_copy(req, raw)
    return label(effective), {'origin': 'frozen-native-teacher', 'transport_request': req,
           'response_sha256': hashlib.sha256(serialized.encode()).hexdigest(),
           'native': evidence, 'pv_prefix_completions': changes}


def exact_terminal(req, p):
    outcome = adjudicate(p)
    other = independent_outcome(p.to_dict())
    if outcome is None or other is None or outcome.winner != other['winner']:
        raise ValueError('independent terminal outcome mismatch')
    raw = {'schema': 'jungle-exact-terminal-label-v1', 'id': req['id'],
           'winner': outcome.winner, 'position_sha256': position_hash(p), 'side': p.side}
    target = [float(outcome.winner == p.side), float(outcome.winner == -p.side), float(outcome.winner == 0)]
    return raw, target, {'origin': 'exact-rule-terminal', 'transport_request': req,
                        'response_sha256': hashlib.sha256(canonical_json(raw).encode()).hexdigest(),
                        'position_sha256': position_hash(p)}


def reuse_bundle(store, bundle, spec):
    """Reuse explicitly supplied frozen TRAIN transport, never scan old datasets."""
    if bundle.get('schema') != 'jungle-label-reuse-bundle-v1' or bundle['teacher_spec'] != spec:
        raise ValueError('reuse requires the identical frozen teacher specification')
    completed = skipped = 0
    for item in bundle['items']:
        task = item['task']
        checked_task(task)
        target, evidence = audit_saved(task['request'], item['raw_response'])
        evidence['reused_from'] = item['source_evidence']
        enqueue_tasks(store, [task], spec)
        key = request_key(task['request'], spec)
        job = store.get(key)
        if job['status'] == 'done':
            skipped += 1
            continue
        # Import is a single-worker operation, claim matching pending job only.
        claim = store.claim('reuse-' + uuid.uuid4().hex, lease_seconds=60, request_key=key)
        if claim is None:
            raise ValueError('reuse job is running/failed; recover its lease or inspect failure first')
        store.complete(key, claim['token'], item['raw_response'], evidence, target)
        completed += 1
    return {'reused': completed, 'already_done': skipped}


def completed_jobs(store, request_keys=None):
    if request_keys is None:
        yield from store.iter_completed()
        return
    if len(request_keys) != len(set(request_keys)):
        raise ValueError('duplicate keys in selected label scope')
    for key in request_keys:
        job = store.get(key)
        if job is None or job['status'] != 'done':
            raise ValueError('selected label is missing or incomplete')
        yield job


def verify_store(store, root, *, request_keys=None, check_integrity=True):
    if check_integrity and (store.connection.execute('PRAGMA integrity_check').fetchone()[0] != 'ok' or list(store.connection.execute('PRAGMA foreign_key_check'))):
        raise ValueError('SQLite integrity/foreign-key check failed')
    count = 0
    specs = {}
    for job in completed_jobs(store, request_keys):
        spec = job['teacher_spec']
        protocol = spec['protocol_path']
        if protocol not in specs:
            specs[protocol] = teacher_binding(root, protocol)[1]
        if spec != specs[protocol] or request_key(job['request'], spec) != job['request_key']:
            raise ValueError('completed request/spec identity mismatch')
        completion = job['completion']
        req = completion['audit']['transport_request']
        if request_key(req, spec) != job['request_key']:
            raise ValueError('raw response transport request changed')
        if completion['audit']['origin'] == 'exact-rule-terminal':
            p = checked_request({k: v for k, v in req.items() if k != 'mode'}).position
            raw, target, evidence = exact_terminal(req, p)
            if raw != completion['raw_response']:
                raise ValueError('terminal response changed')
        else:
            target, evidence = audit_saved(req, completion['raw_response'])
        for field in evidence:
            if completion['audit'].get(field) != evidence[field]:
                raise ValueError('saved audit differs: ' + field)
        if target != completion['target_wld']:
            raise ValueError('saved target differs from audited root WLD')
        for p in job['provenances']:
            proof = p['provenance']
            checked_task({'schema': TASK_SCHEMA, 'request': job['request'], 'position': proof['position'],
                          'position_sha256': proof['position_sha256'], 'provenance': proof, 'role': p['role']})
        count += 1
    stats = store.stats()
    if request_keys is None and (stats['done'] != count or stats['committed_labels'] != count):
        raise ValueError('job/completion count mismatch')
    return {'passed': True, 'verified_labels': count, 'stats': stats, 'teacher_called': False,
            'scope': 'all-completed' if request_keys is None else 'selected-completed'}


def export_rows(store, visits=64, mode='root', *, request_keys=None):
    for job in completed_jobs(store, request_keys):
        if job['role'] != 'train':
            continue
        if job['request']['visits'] != visits or job['request']['mode'] != mode:
            continue
        complete = job['completion']
        for item in job['provenances']:
            proof = item['provenance']
            p = Position.from_dict(proof['position'])
            yield {**observation(p, check_terminal=False), 'dataset_schema': 'jungle-standard-teacher-row-v1',
                'id': proof['candidate_id'], 'position': p.to_dict(), 'position_sha256': position_hash(p),
                'group_id': item['group_id'], 'episode_id': proof['source_game_id'], 'split': 'train',
                'sample_kind': proof.get('sample_kind', 'anchor'), 'parent_id': proof.get('parent_id'),
                'move': proof.get('move'), 'target_wld': complete['target_wld'], 'weight': 1.,
                'request_key': job['request_key'], 'request': job['request'], 'teacher_spec': job['teacher_spec'],
                'teacher': {'target': complete['audit']['origin'], 'visits': job['request']['visits'],
                            'response_id': (json.loads(complete['raw_response']) if isinstance(complete['raw_response'], str)
                                            else complete['raw_response'])['id']}, 'provenance': proof,
                'export_notice': 'TRAIN rows only; experiment manifest, grouping and nonterminal weights still required'}


def work(root, db, protocol, *, max_labels, seconds, output):
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True).strip():
        raise ValueError('commit implementation/config before actual teacher production')
    cfg, spec = teacher_binding(root, protocol)
    if not Path(db).is_file():
        raise ValueError('initialize/enqueue the label store before work')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    deadline = start + seconds
    result = {'schema': 'jungle-label-production-run-v1', 'git_commit': subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(), 'teacher_spec': spec,
        'max_labels': max_labels, 'seconds_budget': seconds, 'teacher_calls': 0, 'completed': 0, 'errors': [],
        'started_utc': datetime.now(timezone.utc).isoformat(), 'training_performed': False}
    lock = Path(str(db) + '.worker.lock')
    with lock.open('x') as stream:
        stream.write(str(os.getpid()) + '\n')
    native = None
    current = None
    try:
        with LabelStore(db) as store:
            store.recover_expired()
            while result['completed'] < max_labels and time.perf_counter() < deadline:
                current = store.claim('native-worker-' + str(os.getpid()), lease_seconds=seconds + 60)
                if current is None:
                    break
                try:
                    if current['role'] != 'train' or current['teacher_spec'] != spec:
                        raise ValueError('worker refuses another role or frozen teacher spec')
                    if current['request'].get('mode') not in ('root', 'recommend'):
                        raise ValueError('worker accepts root/recommend and always extracts root WLD')
                    req = {**current['request'], 'id': current['request_key'][:20] + '@' + current['token']}
                    p = checked_request({k: v for k, v in req.items() if k != 'mode'}).position
                    if adjudicate(p) is not None:
                        raw, target, evidence = exact_terminal(req, p)
                    else:
                        if native is None:
                            native = TeacherSession(root, cfg, output / 'transport', deadline)
                        offset = native.responses.tell()
                        result['teacher_calls'] += 1
                        try:
                            native.ask(req)
                        except ValueError as exc:
                            if str(exc) != 'immobile source requires immediate surrender':
                                raise
                        with (native.folder / 'responses.jsonl').open() as stream:
                            stream.seek(offset)
                            raw = stream.readline()
                        target, evidence = audit_saved(req, raw)
                        evidence['transport_folder'] = str(output / 'transport')
                    store.complete(current['request_key'], current['token'], raw, evidence, target)
                    result['completed'] += 1
                    current = None
                    print('labels committed:', result['completed'], 'native calls:', result['teacher_calls'], flush=True)
                except (Exception, KeyboardInterrupt) as exc:
                    retryable = isinstance(exc, (TimeoutError, OSError, KeyboardInterrupt))
                    store.fail(current['request_key'], current['token'], type(exc).__name__ + ': ' + str(exc), retryable=retryable)
                    current = None
                    result['errors'].append({'type': type(exc).__name__, 'error': str(exc), 'retryable': retryable})
                    break
            result['stats'] = store.stats()
    finally:
        if native is not None:
            try:
                native.close()
            except Exception as exc:
                result['errors'].append({'type': type(exc).__name__, 'error': 'teacher cleanup: ' + str(exc)})
        lock.unlink(missing_ok=True)
        result['elapsed_seconds'] = time.perf_counter() - start
        (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', default='artifacts/data/standard-labels/labels.sqlite3')
    parser.add_argument('--teacher', default='configs/experiments/teacher-v2-v1.json')
    subs = parser.add_subparsers(dest='action', required=True)
    subs.add_parser('init'); subs.add_parser('status'); subs.add_parser('verify')
    prepare = subs.add_parser('prepare-package')
    prepare.add_argument('--package', required=True); prepare.add_argument('--sha256', required=True)
    prepare.add_argument('--output', required=True); prepare.add_argument('--visits', type=int, default=64)
    prepare.add_argument('--limit', type=int, default=0)
    prepare.add_argument('--anchors-only', action='store_true')
    prepare.add_argument('--mode', choices=('root', 'recommend'), default='root')
    enqueue = subs.add_parser('enqueue'); enqueue.add_argument('--tasks', required=True)
    reuse = subs.add_parser('reuse'); reuse.add_argument('--bundle', required=True)
    run = subs.add_parser('work'); run.add_argument('--max-labels', type=int, default=64)
    run.add_argument('--seconds', type=float, default=300); run.add_argument('--output', required=True)
    export = subs.add_parser('export'); export.add_argument('--output', required=True)
    export.add_argument('--visits', type=int, default=64)
    export.add_argument('--mode', choices=('root', 'recommend'), default='root')
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    os.chdir(root)
    if args.action == 'prepare-package':
        if args.limit < 0 or not 1 <= args.visits <= 64:
            parser.error('limit >=0 and visits 1..64')
        result = immutable_jsonl(args.output, prepare_package(args.package, args.sha256, visits=args.visits,
                                                             limit=args.limit, anchors_only=args.anchors_only, mode=args.mode))
    elif args.action == 'work':
        if args.max_labels <= 0 or not 0 < args.seconds <= 3600:
            parser.error('max-labels >0 and seconds in (0,3600]')
        result = work(root, args.db, args.teacher, max_labels=args.max_labels, seconds=args.seconds, output=args.output)
    else:
        with LabelStore(args.db, readonly=args.action in ('status', 'verify', 'export')) as store:
            if args.action in ('init', 'status'):
                result = store.stats()
            elif args.action == 'verify':
                result = verify_store(store, root)
            elif args.action == 'export':
                if not 1 <= args.visits <= 64:
                    parser.error('export visits must be in 1..64')
                result = {**verify_store(store, root), 'export': immutable_jsonl(args.output, export_rows(store, args.visits, args.mode))}
            else:
                _, spec = teacher_binding(root, args.teacher)
                result = enqueue_tasks(store, jsonl(args.tasks), spec) if args.action == 'enqueue' else reuse_bundle(
                    store, json.loads(Path(args.bundle).read_text()), spec)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result.get('errors') else 0


if __name__ == '__main__':
    raise SystemExit(main())
