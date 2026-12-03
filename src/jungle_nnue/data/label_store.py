"""Durable, token-fenced standard-library store for audited teacher labels.

The store persists semantic requests and provenance; the adapter validates game
rules and teacher responses. A crash after computation but before completion may
repeat a physical teacher call. Committed labels are never recomputed or replaced.
"""

from collections.abc import Mapping
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import time
from urllib.parse import quote
import uuid


SCHEMA = 'jungle-standard-label-store-v1'
ROLES = ('train', 'dev', 'confirmation')
STATUSES = ('pending', 'running', 'done', 'failed')


class StoreConflict(ValueError):
    """An immutable identity, source group, or data role would be changed."""


class StaleClaim(ValueError):
    """The worker no longer owns an unexpired claim."""


def canonical_json(value):
    """Reject non-JSON/nonfinite values and retain exact JSON-level content."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def request_key(request, teacher_spec):
    """Same conservative identity as search_leaf_labels.request_identity."""
    if not isinstance(request, Mapping) or not isinstance(teacher_spec, Mapping):
        raise ValueError('request and teacher spec must be JSON objects')
    if not isinstance(request.get('id'), str) or not request['id']:
        raise ValueError('request transport id must be a nonempty string')
    if not teacher_spec:
        raise ValueError('teacher spec cannot be empty')
    value = {'request': {k: v for k, v in request.items() if k != 'id'},
             'teacher': dict(teacher_spec)}
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _nonempty(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(field + ' must be a nonempty string')
    return value


def _time(now):
    value = time.time() if now is None else now
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('time must be finite')
    return float(value)


def _lease(seconds):
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('lease duration must be finite and positive')
    return float(seconds)


def _target(values):
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError('target must have three probabilities in W/L/D order')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
           not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError('target must be a finite probability simplex')
    if abs(sum(values) - 1) > 1e-6:
        raise ValueError('target probabilities must sum to one')
    return [float(v) for v in values]


class LabelStore:
    """One connection per worker; write transactions use BEGIN IMMEDIATE.

    ``provenance`` requires ``source``, ``source_game_id``, and ``candidate_id``.
    Extra JSON fields (raw hashes, source aliases, state/row metadata) are immutable.
    Discovering a new cross-role or cross-group connection fails closed; this store
    does not silently merge historical splits or apply public-prefix exceptions.
    """

    def __init__(self, path, *, readonly=False):
        self.path = Path(path)
        self.readonly = readonly
        if readonly:
            uri = 'file:' + quote(str(self.path.resolve()), safe='/') + '?mode=ro'
            self.connection = sqlite3.connect(uri, uri=True, isolation_level=None, timeout=10)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path, isolation_level=None, timeout=10)
        self.connection.row_factory = sqlite3.Row
        try:
            self.connection.execute('PRAGMA foreign_keys=ON')
            existing = {row[0] for row in self.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            if existing:
                if 'metadata' not in existing:
                    raise ValueError('not a label-store database')
                schema = self.connection.execute(
                    "SELECT value FROM metadata WHERE key='schema'").fetchone()
                if schema is None or schema[0] != SCHEMA:
                    raise ValueError('unsupported label-store schema')
            elif readonly:
                raise ValueError('empty label-store database')
            else:
                self._initialize()
            if not readonly:
                self.connection.execute('PRAGMA journal_mode=WAL')
                self.connection.execute('PRAGMA synchronous=FULL')
        except BaseException:
            self.connection.close()
            raise

    def _initialize(self):
        statements = [
            'CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)',
            'CREATE TABLE teachers (teacher_key TEXT PRIMARY KEY, spec_json TEXT NOT NULL)',
            "CREATE TABLE groups (group_id TEXT PRIMARY KEY, role TEXT NOT NULL CHECK(role IN ('train','dev','confirmation')))",
            '''CREATE TABLE source_games (
                source TEXT NOT NULL, source_game_id TEXT NOT NULL,
                group_id TEXT NOT NULL REFERENCES groups(group_id), role TEXT NOT NULL,
                PRIMARY KEY(source, source_game_id))''',
            '''CREATE TABLE jobs (
                request_key TEXT PRIMARY KEY, teacher_key TEXT NOT NULL REFERENCES teachers(teacher_key),
                request_json TEXT NOT NULL, role TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending','running','done','failed')),
                attempts INTEGER NOT NULL CHECK(attempts >= 0),
                max_attempts INTEGER NOT NULL CHECK(max_attempts > 0),
                claim_token TEXT, worker_id TEXT, lease_until REAL, last_error TEXT,
                created_at REAL NOT NULL, updated_at REAL NOT NULL, done_at REAL)''',
            '''CREATE TABLE provenances (
                provenance_key TEXT PRIMARY KEY, source TEXT NOT NULL, source_game_id TEXT NOT NULL,
                candidate_id TEXT NOT NULL, group_id TEXT NOT NULL REFERENCES groups(group_id),
                role TEXT NOT NULL, provenance_json TEXT NOT NULL,
                FOREIGN KEY(source, source_game_id) REFERENCES source_games(source, source_game_id),
                UNIQUE(source, candidate_id))''',
            '''CREATE TABLE job_provenances (
                request_key TEXT NOT NULL REFERENCES jobs(request_key),
                provenance_key TEXT NOT NULL REFERENCES provenances(provenance_key),
                PRIMARY KEY(request_key, provenance_key))''',
            '''CREATE TABLE labels (
                request_key TEXT PRIMARY KEY REFERENCES jobs(request_key),
                raw_response_json TEXT NOT NULL, audit_json TEXT NOT NULL,
                target_wld_json TEXT NOT NULL, completed_at REAL NOT NULL)''',
            'CREATE INDEX jobs_status_created ON jobs(status, created_at, request_key)',
        ]
        with self._transaction():
            for statement in statements:
                self.connection.execute(statement)
            self.connection.execute('INSERT INTO metadata VALUES (?,?)', ('schema', SCHEMA))

    @contextmanager
    def _transaction(self):
        if self.readonly:
            raise ValueError('label store is read-only')
        self.connection.execute('BEGIN IMMEDIATE')
        try:
            yield
            self.connection.execute('COMMIT')
        except BaseException:
            self.connection.execute('ROLLBACK')
            raise

    def enqueue(self, request, teacher_spec, provenance, *, role, group_id, max_attempts=3):
        key = request_key(request, teacher_spec)
        if role not in ROLES:
            raise ValueError('unsupported data role')
        _nonempty(group_id, 'group_id')
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError('max_attempts must be a positive integer')
        if not isinstance(provenance, Mapping):
            raise ValueError('provenance must be a JSON object')
        source = _nonempty(provenance.get('source'), 'source')
        source_game_id = _nonempty(provenance.get('source_game_id'), 'source_game_id')
        candidate_id = _nonempty(provenance.get('candidate_id'), 'candidate_id')
        provenance_json = canonical_json(dict(provenance))
        provenance_key = hashlib.sha256(canonical_json([source, candidate_id]).encode()).hexdigest()
        teacher_json = canonical_json(dict(teacher_spec))
        teacher_key = hashlib.sha256(teacher_json.encode()).hexdigest()
        request_json = canonical_json(dict(request))
        now = _time(None)
        with self._transaction():
            old_group = self.connection.execute('SELECT role FROM groups WHERE group_id=?', (group_id,)).fetchone()
            if old_group and old_group['role'] != role:
                raise StoreConflict('group already belongs to another role')
            old_game = self.connection.execute(
                'SELECT group_id,role FROM source_games WHERE source=? AND source_game_id=?',
                (source, source_game_id)).fetchone()
            if old_game and (old_game['group_id'] != group_id or old_game['role'] != role):
                raise StoreConflict('source game already belongs to another group or role')
            old_provenance = self.connection.execute(
                'SELECT * FROM provenances WHERE provenance_key=?', (provenance_key,)).fetchone()
            if old_provenance and (old_provenance['provenance_json'] != provenance_json or
                                   old_provenance['group_id'] != group_id or old_provenance['role'] != role):
                raise StoreConflict('candidate provenance cannot be overwritten')
            old_job = self.connection.execute('SELECT * FROM jobs WHERE request_key=?', (key,)).fetchone()
            if old_job:
                if old_job['role'] != role:
                    raise StoreConflict('same semantic request cannot cross data roles')
                if old_job['max_attempts'] != max_attempts:
                    raise StoreConflict('job retry limit cannot be changed by reenqueuing')
                groups = {r[0] for r in self.connection.execute(
                    '''SELECT p.group_id FROM job_provenances jp JOIN provenances p
                       USING(provenance_key) WHERE jp.request_key=?''', (key,))}
                if groups and groups != {group_id}:
                    raise StoreConflict('same semantic request connects distinct frozen groups')
                semantic_old = {k: v for k, v in json.loads(old_job['request_json']).items() if k != 'id'}
                if semantic_old != {k: v for k, v in request.items() if k != 'id'}:
                    raise StoreConflict('request identity collision')
            self.connection.execute('INSERT OR IGNORE INTO groups VALUES (?,?)', (group_id, role))
            self.connection.execute('INSERT OR IGNORE INTO source_games VALUES (?,?,?,?)',
                                    (source, source_game_id, group_id, role))
            self.connection.execute('INSERT OR IGNORE INTO teachers VALUES (?,?)', (teacher_key, teacher_json))
            if not old_job:
                self.connection.execute(
                    '''INSERT INTO jobs (request_key,teacher_key,request_json,role,status,attempts,
                       max_attempts,created_at,updated_at) VALUES (?,?,?,?,'pending',0,?,?,?)''',
                    (key, teacher_key, request_json, role, max_attempts, now, now))
            self.connection.execute('INSERT OR IGNORE INTO provenances VALUES (?,?,?,?,?,?,?)',
                (provenance_key, source, source_game_id, candidate_id, group_id, role, provenance_json))
            added = self.connection.execute('INSERT OR IGNORE INTO job_provenances VALUES (?,?)',
                                            (key, provenance_key)).rowcount == 1
            return {'request_key': key, 'created': old_job is None, 'provenance_added': added,
                    'status': old_job['status'] if old_job else 'pending'}

    def _recover_expired(self, now):
        return self.connection.execute(
            '''UPDATE jobs SET status=CASE WHEN attempts < max_attempts THEN 'pending' ELSE 'failed' END,
               claim_token=NULL, worker_id=NULL, lease_until=NULL, last_error='claim lease expired',
               updated_at=? WHERE status='running' AND lease_until<=?''', (now, now)).rowcount

    def recover_expired(self, *, now=None):
        now = _time(now)
        with self._transaction():
            return self._recover_expired(now)

    def claim(self, worker_id, *, lease_seconds=300, now=None, request_key=None):
        _nonempty(worker_id, 'worker_id')
        now = _time(now)
        lease_until = now + _lease(lease_seconds)
        if not math.isfinite(lease_until):
            raise ValueError('lease expiry must be finite')
        with self._transaction():
            self._recover_expired(now)
            query = "SELECT * FROM jobs WHERE status='pending' AND attempts<max_attempts"
            params = ()
            if request_key is not None:
                query += ' AND request_key=?'
                params = (request_key,)
            row = self.connection.execute(query + ' ORDER BY created_at,request_key LIMIT 1', params).fetchone()
            if row is None:
                return None
            token = uuid.uuid4().hex
            self.connection.execute(
                '''UPDATE jobs SET status='running',attempts=attempts+1,claim_token=?,worker_id=?,
                   lease_until=?,updated_at=? WHERE request_key=?''',
                (token, worker_id, lease_until, now, row['request_key']))
            return {**self._decode_job(row), 'status': 'running', 'attempts': row['attempts'] + 1,
                    'token': token, 'claim_token': token, 'worker_id': worker_id, 'lease_until': lease_until}

    def _owned(self, key, token, now):
        row = self.connection.execute('SELECT * FROM jobs WHERE request_key=?', (key,)).fetchone()
        if row is None or row['status'] != 'running' or not token or row['claim_token'] != token or row['lease_until'] <= now:
            raise StaleClaim('claim token is stale, expired, or not running')
        return row

    def renew(self, key, token, *, lease_seconds=300, now=None):
        now = _time(now)
        expiry = now + _lease(lease_seconds)
        if not math.isfinite(expiry):
            raise ValueError('lease expiry must be finite')
        with self._transaction():
            self._owned(key, token, now)
            self.connection.execute('UPDATE jobs SET lease_until=?,updated_at=? WHERE request_key=?',
                                    (expiry, now, key))
        return expiry

    def complete(self, key, token, raw_response, audit, target_wld, *, now=None):
        now = _time(now)
        if not isinstance(raw_response, (Mapping, str)) or not isinstance(audit, Mapping):
            raise ValueError('response must be JSON object/text; audit must be a JSON object')
        response_json = canonical_json(dict(raw_response) if isinstance(raw_response, Mapping) else raw_response)
        audit_json = canonical_json(dict(audit))
        target_json = canonical_json(_target(target_wld))
        with self._transaction():
            self._owned(key, token, now)
            self.connection.execute('INSERT INTO labels VALUES (?,?,?,?,?)',
                                    (key, response_json, audit_json, target_json, now))
            self.connection.execute(
                '''UPDATE jobs SET status='done',claim_token=NULL,worker_id=NULL,lease_until=NULL,
                   last_error=NULL,updated_at=?,done_at=? WHERE request_key=?''', (now, now, key))

    def fail(self, key, token, error, *, retryable=True, now=None):
        now = _time(now)
        _nonempty(error, 'error')
        if type(retryable) is not bool:
            raise ValueError('retryable must be boolean')
        with self._transaction():
            row = self._owned(key, token, now)
            status = 'pending' if retryable and row['attempts'] < row['max_attempts'] else 'failed'
            self.connection.execute(
                '''UPDATE jobs SET status=?,claim_token=NULL,worker_id=NULL,lease_until=NULL,
                   last_error=?,updated_at=? WHERE request_key=?''', (status, error, now, key))
            return status

    def _decode_job(self, row):
        result = dict(row)
        result['request'] = json.loads(result.pop('request_json'))
        teacher = self.connection.execute('SELECT spec_json FROM teachers WHERE teacher_key=?',
                                          (result['teacher_key'],)).fetchone()
        result['teacher_spec'] = json.loads(teacher[0])
        result['provenances'] = [
            {'provenance': json.loads(p['provenance_json']), 'role': p['role'], 'group_id': p['group_id']}
            for p in self.connection.execute(
                '''SELECT p.* FROM job_provenances jp JOIN provenances p USING(provenance_key)
                   WHERE jp.request_key=? ORDER BY p.source,p.candidate_id''', (result['request_key'],))]
        completion = self.connection.execute('SELECT * FROM labels WHERE request_key=?',
                                             (result['request_key'],)).fetchone()
        if completion:
            result['completion'] = {'raw_response': json.loads(completion['raw_response_json']),
                                    'audit': json.loads(completion['audit_json']),
                                    'target_wld': json.loads(completion['target_wld_json']),
                                    'completed_at': completion['completed_at']}
        else:
            result['completion'] = None
        return result

    def get(self, key):
        row = self.connection.execute('SELECT * FROM jobs WHERE request_key=?', (key,)).fetchone()
        return self._decode_job(row) if row is not None else None

    def stats(self):
        result = dict.fromkeys(STATUSES, 0)
        result.update({row[0]: row[1] for row in self.connection.execute(
            'SELECT status,COUNT(*) FROM jobs GROUP BY status')})
        result['total'] = sum(result.values())
        result['provenances'] = self.connection.execute('SELECT COUNT(*) FROM provenances').fetchone()[0]
        result['committed_labels'] = self.connection.execute('SELECT COUNT(*) FROM labels').fetchone()[0]
        result['attempts'] = self.connection.execute('SELECT COALESCE(SUM(attempts),0) FROM jobs').fetchone()[0]
        return result

    def iter_completed(self, *, role=None):
        """Read only: no claims, lease recovery, or source-role reassignment."""
        if role is not None and role not in ROLES:
            raise ValueError('unsupported data role')
        query = "SELECT * FROM jobs WHERE status='done'"
        params = ()
        if role is not None:
            query += ' AND role=?'
            params = (role,)
        query += ' ORDER BY request_key'
        for row in self.connection.execute(query, params):
            yield self._decode_job(row)

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
