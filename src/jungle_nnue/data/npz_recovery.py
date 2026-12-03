"""Resumable archive registry: observe everything, seal isolation, then label."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time
import uuid
import zipfile

import numpy as np

from .development import sha256_file
from .katago_v201 import RawRow, board_family, decode_row
from .label_production import TASK_SCHEMA, checked_task, enqueue_tasks, immutable_jsonl, jsonl, teacher_binding
from .label_store import LabelStore, canonical_json
from .npz_recovery_decode import decode_arrays
from .paired_supervision import numeric_arrays
from .recovery_isolation import build_protection
from ..engine.game import position_hash
from ..engine.rules import Position, adjudicate
from ..engine.verification import independent_outcome

SCHEMA = 'jungle-npz-recovery-registry-v1'
POLICY = 'standard-board-restart-400-200-v1'
CODE = ('src/jungle_nnue/data/npz_recovery.py',
        'src/jungle_nnue/data/npz_recovery_decode.py',
        'src/jungle_nnue/data/recovery_isolation.py',
        'src/jungle_nnue/data/katago_v201.py',
        'src/jungle_nnue/data/paired_supervision.py',
        'src/jungle_nnue/data/label_production.py',
        'src/jungle_nnue/data/label_store.py',
        'src/jungle_nnue/engine/rules.py',
        'src/jungle_nnue/engine/context.py',
        'src/jungle_nnue/engine/game.py',
        'src/jungle_nnue/engine/verification.py',
        'src/jungle_nnue/engine/teacher.py',
        'src/jungle_nnue/captures.py',
        'src/jungle_nnue/features.py')
DDL = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE members(id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, bytes INTEGER NOT NULL,
 crc INTEGER NOT NULL, sha256 TEXT, rows INTEGER, stats TEXT, done INTEGER NOT NULL DEFAULT 0);
CREATE TABLE games(id INTEGER PRIMARY KEY, key BLOB UNIQUE NOT NULL, parent INTEGER NOT NULL DEFAULT 0,
 size INTEGER NOT NULL DEFAULT 1, canonical BLOB NOT NULL, protected INTEGER NOT NULL DEFAULT 0,
 observed INTEGER NOT NULL DEFAULT 0);
CREATE TABLE families(key BLOB PRIMARY KEY, owner INTEGER, protected INTEGER NOT NULL DEFAULT 0) WITHOUT ROWID;
CREATE TABLE public(key BLOB PRIMARY KEY) WITHOUT ROWID;
CREATE TABLE states(key BLOB PRIMARY KEY, board BLOB NOT NULL, family BLOB NOT NULL,
 game INTEGER NOT NULL, member INTEGER NOT NULL, row INTEGER NOT NULL, stage INTEGER NOT NULL,
 pieces INTEGER NOT NULL, occurrences INTEGER NOT NULL, stage_mask INTEGER NOT NULL) WITHOUT ROWID;
CREATE TABLE prepared_proofs(key BLOB PRIMARY KEY, task_sha256 TEXT NOT NULL) WITHOUT ROWID;
"""


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


class StorageBudget(ValueError):
    pass


def archive_inventory(path, cfg):
    path = Path(path)
    stat = path.stat()
    if stat.st_size != cfg['archive_bytes']:
        raise ValueError('archive byte count differs from pinned verification')
    with zipfile.ZipFile(path) as archive:
        inventory = [(i.filename, i.file_size, i.CRC, i.compress_size) for i in archive.infolist()]
    if len({i[0] for i in inventory}) != len(inventory):
        raise ValueError('archive has ambiguous duplicate member names')
    members = sorted((n, size, crc) for n, size, crc, _ in inventory if n.endswith('.npz'))
    if len(members) != cfg['expected_npz_members']:
        raise ValueError('NPZ inventory differs from pinned count')
    if any(size > cfg['max_member_bytes'] for _, size, _ in members):
        raise ValueError('NPZ compressed container exceeds configured bound')
    return {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
            'central_directory_sha256': digest(inventory),
            'prior_verified_sha256': cfg['archive_sha256_from_prior_verification'],
            'source_revision': cfg['source_revision']}, members


@contextmanager
def exclusive(path, recover=False):
    lock = Path(str(path) + '.scan.lock')
    if recover and lock.exists():
        if os.name == 'nt':
            raise ValueError('Windows lock recovery requires checking the recorded process and removing the stale lock manually')
        pid = int(lock.read_text().strip())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            lock.unlink()
        else:
            raise ValueError('recorded scanner still exists; do not remove its lock')
    with lock.open('x') as stream:
        stream.write(str(os.getpid()) + '\n')
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


class Registry:
    def __init__(self, path, readonly=False):
        self.path = Path(path).resolve()
        self.readonly = readonly
        if readonly:
            self.db = sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True, isolation_level=None)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA busy_timeout=30000')
        self.db.execute('PRAGMA cache_size=-65536')
        self.db.execute('PRAGMA temp_store=MEMORY')
        self.parents = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.db.close()

    def get(self, key):
        row = self.db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()
        if row is None:
            raise ValueError('registry is uninitialized: ' + key)
        return json.loads(row[0])

    def set(self, key, value):
        self.db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)', (key, canonical_json(value)))

    def check_storage(self, extra=0):
        cfg = self.get('config')
        footprint = sum(p.stat().st_size for p in self.path.parent.rglob('*') if p.is_file())
        free = shutil.disk_usage(self.path.parent).free
        if free < cfg['reserve_free_bytes'] + extra or footprint + extra > cfg['max_registry_bytes']:
            raise StorageBudget('registry directory/transaction exceeds storage budget: ' +
                                canonical_json({'bytes': footprint, 'free_bytes': free, 'reserve_extra': extra}))

    @contextmanager
    def transaction(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            yield
            self.db.execute('COMMIT')
        except BaseException:
            self.db.execute('ROLLBACK')
            self.parents.clear()
            raise

    def initialize(self, root, cfg, archive, protection):
        if self.db.execute("SELECT name FROM sqlite_master WHERE name='meta'").fetchone():
            raise ValueError('registry already initialized')
        binding, members = archive_inventory(archive, cfg)
        self.db.executescript(DDL)
        with self.transaction():
            self.set('schema', SCHEMA)
            self.set('config', cfg)
            self.set('archive', binding)
            self.set('code', {p: sha256_file(root / p) for p in CODE})
            self.set('code_lineage', [])
            self.set('protection', protection)
            self.set('protection_sha256', digest(protection))
            self.set('sealed', None)
            self.set('totals', {})
            self.db.executemany('INSERT INTO members(id,name,bytes,crc) VALUES(?,?,?,?)',
                                ((i, *m) for i, m in enumerate(members, 1)))
            self.db.executemany('INSERT INTO games(key,canonical,protected) VALUES(?,?,1)',
                                ((bytes.fromhex(k), bytes.fromhex(k)) for k in protection['blocked_games']))
            self.db.executemany('INSERT INTO families(key,protected) VALUES(?,1)',
                                ((bytes.fromhex(k),) for k in protection['blocked_families']))
            self.db.executemany('INSERT INTO public VALUES(?)',
                                ((bytes.fromhex(k),) for k in protection['public_families']))
        return self.status()

    def validate(self, root, cfg, archive, *, inputs=True):
        if self.get('schema') != SCHEMA or self.get('config') != cfg:
            raise ValueError('registry schema/config changed; create a new registry')
        if archive_inventory(archive, cfg)[0] != self.get('archive'):
            raise ValueError('source archive identity changed')
        for path, expected in self.get('code').items():
            if sha256_file(root / path) != expected:
                raise ValueError('frozen importer changed: ' + path)
        protection = self.get('protection')
        if digest(protection) != self.get('protection_sha256'):
            raise ValueError('registry protection manifest changed')
        if inputs:
            for item in protection['inputs']:
                if sha256_file(root / item['path']) != item['sha256']:
                    raise ValueError('protection input changed: ' + item['path'])

    def root(self, game):
        path = []
        while True:
            parent = self.parents.get(game)
            if parent is None:
                row = self.db.execute('SELECT parent FROM games WHERE id=?', (game,)).fetchone()
                if row is None:
                    raise ValueError('missing graph game')
                parent = row[0]
                self.parents[game] = parent
            if not parent:
                break
            path.append(game)
            game = parent
        for item in path:
            self.parents[item] = game
        return game

    def union(self, left, right):
        left, right = self.root(left), self.root(right)
        if left == right:
            return left
        a = self.db.execute('SELECT size,canonical,protected FROM games WHERE id=?', (left,)).fetchone()
        b = self.db.execute('SELECT size,canonical,protected FROM games WHERE id=?', (right,)).fetchone()
        if a['size'] < b['size']:
            left, right, a, b = right, left, b, a
        self.db.execute('UPDATE games SET parent=? WHERE id=?', (left, right))
        self.parents[right] = left
        self.db.execute('UPDATE games SET size=?,canonical=?,protected=? WHERE id=?',
                        (a['size'] + b['size'], min(a['canonical'], b['canonical']),
                         max(a['protected'], b['protected']), left))
        return left

    def ingest(self, member, arrays, npz_sha256):
        """A whole member and all graph evidence commit together or roll back."""
        if self.get('sealed') is not None:
            raise ValueError('sealed registry cannot accept new observations')
        decoded = decode_arrays(arrays, self.get('config')['decode_chunk_rows'])
        if not decoded['valid'].all():
            counts = Counter(decoded['error_codes'][~decoded['valid']].tolist())
            raise ValueError('cannot seal incomplete association evidence: ' + canonical_json(dict(counts)))
        n = len(arrays[0])
        # Vector unique only within this bounded member, never over the full archive.
        board_array = (decoded['boards'] + 8).astype(np.uint8)
        unique, first, inverse = np.unique(board_array.view('V63').reshape(n),
                                          return_index=True, return_inverse=True)
        boards = [v.tobytes() for v in unique]
        family_keys = [hashlib.sha256(b'0:draw:none:' + min(b,
                       bytes(np.frombuffer(b, dtype=np.uint8).reshape(9, 7)[:, ::-1].flatten()))).digest()
                       for b in boards]
        t = arrays[2]
        chunks = t[:, 41:47].astype(np.uint64)
        hashes = np.empty((n, 2), dtype='>u8')
        hashes[:, 0] = chunks[:, 0] | (chunks[:, 1] << 22) | (chunks[:, 2] << 44)
        hashes[:, 1] = chunks[:, 3] | (chunks[:, 4] << 22) | (chunks[:, 5] << 44)
        keys, game_inverse = np.unique(hashes.view('V16').reshape(n), return_inverse=True)
        self.parents.clear()
        with self.transaction():
            if self.db.execute('SELECT done FROM members WHERE id=?', (member['id'],)).fetchone()[0]:
                raise ValueError('member already committed')
            game_keys = [v.tobytes() for v in keys]
            self.db.executemany('INSERT INTO games(key,canonical,observed) VALUES(?,?,1) '
                                'ON CONFLICT(key) DO UPDATE SET observed=1', ((k, k) for k in game_keys))
            game_ids = [self.db.execute('SELECT id FROM games WHERE key=?', (k,)).fetchone()[0] for k in game_keys]
            public = {r[0] for r in self.db.execute('SELECT key FROM public')}
            # A temporary family owner table permits indexed bulk discovery of
            # existing relationships; do not issue one disk SELECT per raw row.
            owners = {}
            for i, family in enumerate(family_keys):
                if family not in public:
                    owners.setdefault(family, game_ids[int(game_inverse[int(first[i])])])
            self.db.execute('CREATE TEMP TABLE IF NOT EXISTS incoming(key BLOB PRIMARY KEY, owner INTEGER) WITHOUT ROWID')
            self.db.execute('DELETE FROM incoming')
            self.db.executemany('INSERT INTO incoming VALUES(?,?)', owners.items())
            # CROSS JOIN fixes the loop order: the bounded incoming table must
            # lead. Without it SQLite scans the entire cumulative family table
            # once per member, even though both tables have primary-key indexes.
            for row in self.db.execute('SELECT i.owner,f.owner,f.protected FROM incoming i CROSS JOIN families f USING(key)').fetchall():
                if row[1] is not None:
                    self.union(row[0], row[1])
                if row[2]:
                    self.db.execute('UPDATE games SET protected=1 WHERE id=?', (self.root(row[0]),))
            # Every row participates, including duplicate inventory and stages.
            pairs = np.unique(np.column_stack((inverse, game_inverse)), axis=0)
            for family_index, game_index in pairs:
                family = family_keys[int(family_index)]
                if family not in public:
                    self.union(owners[family], game_ids[int(game_index)])
            self.db.execute('INSERT OR IGNORE INTO families SELECT key,owner,0 FROM incoming')
            self.db.execute('UPDATE families SET owner=(SELECT owner FROM incoming WHERE incoming.key=families.key) '
                            'WHERE owner IS NULL AND key IN (SELECT key FROM incoming)')
            eligible = decoded['standard_inventory'].copy()
            eligible &= ~((decoded['boards'][:, 59] < 0) & (decoded['boards'][:, 3] > 0))
            public_rows = np.array([family_keys[i] in public for i in inverse])
            eligible &= ~public_rows
            chosen = {}
            for index in np.flatnonzero(eligible):
                b = int(inverse[index])
                stage = int(arrays[1][index, 0])
                item = chosen.setdefault(b, [int(index), 0, 0])
                item[1] += 1
                item[2] |= 1 << stage
            start_changes = self.db.total_changes
            self.db.executemany('INSERT INTO states VALUES(?,?,?,?,?,?,?,?,?,?) '
                'ON CONFLICT(key) DO UPDATE SET occurrences=occurrences+excluded.occurrences, '
                'stage_mask=stage_mask|excluded.stage_mask',
                ((hashlib.sha256(boards[b]).digest(), boards[b], family_keys[b],
                  game_ids[int(game_inverse[index])], member['id'], index, int(arrays[1][index, 0]),
                  63 - boards[b].count(8), count, mask) for b, (index, count, mask) in chosen.items()))
            stats = {'observations': n, 'standard_inventory': int(decoded['standard_inventory'].sum()),
                     'stage0': int((arrays[1][:, 0] == 0).sum()), 'stage1': int((arrays[1][:, 0] == 1).sum()),
                     'public_observations': int(public_rows.sum()), 'eligible_observations': int(eligible.sum()),
                     'member_unique_boards': len(boards), 'member_games': len(game_keys),
                     'member_candidate_boards': len(chosen),
                     'state_upserts': self.db.total_changes - start_changes}
            self.db.execute('UPDATE members SET sha256=?,rows=?,stats=?,done=1 WHERE id=?',
                            (npz_sha256, n, canonical_json(stats), member['id']))
            totals = Counter(self.get('totals'))
            totals.update(stats)
            self.set('totals', dict(totals))
            self.check_storage()
        return stats

    def status(self):
        inventory = self.db.execute('SELECT COUNT(*),SUM(done),COALESCE(SUM(rows),0) FROM members').fetchone()
        return {'schema': SCHEMA, 'members_total': inventory[0], 'members_done': inventory[1],
                'observations': inventory[2], 'totals': self.get('totals'), 'sealed': self.get('sealed'),
                'database_bytes': self.path.stat().st_size, 'teacher_called': False, 'training_performed': False}

    def seal(self):
        if self.get('sealed') is not None:
            return self.status()
        if self.db.execute('SELECT COUNT(*) FROM members WHERE done=0').fetchone()[0]:
            raise ValueError('all bound members must finish before TRAIN isolation can be sealed')
        self.check_storage(self.db.execute('SELECT COUNT(*) FROM games').fetchone()[0] * 512 + 1048576)
        if self.db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise ValueError('registry integrity check failed')
        self.parents.clear()
        with self.transaction():
            # Finalize every game, not just current candidates. Bounded iterator.
            last = 0
            while True:
                batch = self.db.execute('SELECT id FROM games WHERE id>? ORDER BY id LIMIT 10000', (last,)).fetchall()
                if not batch:
                    break
                for item in batch:
                    game = item[0]
                    root = self.root(game)
                    state = self.db.execute('SELECT canonical,protected FROM games WHERE id=?', (root,)).fetchone()
                    self.db.execute('UPDATE games SET parent=?,canonical=?,protected=? WHERE id=?',
                                    (0 if root == game else root, state[0], state[1], game))
                last = batch[-1][0]
                self.parents.clear()
            summary = dict(self.db.execute('SELECT protected,COUNT(*) FROM states JOIN games ON states.game=games.id GROUP BY protected'))
            components = self.db.execute('SELECT COUNT(*),COALESCE(MAX(size),0) FROM games WHERE parent=0 AND observed=1').fetchone()
            bound = {'schema': 'jungle-npz-recovery-seal-v1', 'policy': POLICY,
                     'config_sha256': digest(self.get('config')), 'code': self.get('code'),
                     'code_lineage': self.get('code_lineage'),
                     'protection_sha256': self.get('protection_sha256'), 'archive': self.get('archive'),
                     'members_sha256': digest([tuple(r) for r in self.db.execute(
                         'SELECT name,bytes,crc,sha256,rows FROM members ORDER BY id')]),
                     'candidate_boards': sum(summary.values()), 'unprotected_candidate_boards': summary.get(0, 0),
                     'protected_candidate_boards': summary.get(1, 0),
                     'observed_components': components[0], 'largest_component_games': components[1],
                     'family_count': self.db.execute('SELECT COUNT(*) FROM families').fetchone()[0],
                     'raw_game_count': self.db.execute('SELECT COUNT(*) FROM games WHERE observed=1').fetchone()[0]}
            self.set('sealed', {**bound, 'sha256': digest(bound)})
            self.check_storage()
        return self.status()

    def selected(self, limit, after='', per_component=256):
        seal = self.get('sealed')
        if seal is None:
            raise ValueError('cannot prepare tasks from an unsealed graph')
        if not 0 < limit <= 100000 or per_component <= 0:
            raise ValueError('batch limit in 1..100000 and positive component limit required')
        lower = bytes.fromhex(after) if after else b''
        counts = Counter()
        count = 0
        started = time.monotonic()
        self.selection_progress = {'examined': 0, 'last_state_key': after, 'stop_reason': 'exhausted'}
        for row in self.db.execute('SELECT s.*,g.canonical FROM states s JOIN games g ON s.game=g.id '
                                   'WHERE g.protected=0 AND s.key>? ORDER BY s.key', (lower,)):
            if (self.selection_progress['examined'] >= 1000000 or time.monotonic() - started >= 300):
                self.selection_progress['stop_reason'] = 'selection_budget'
                return
            self.selection_progress['examined'] += 1
            self.selection_progress['last_state_key'] = row['key'].hex()
            if counts[row['canonical']] >= per_component:
                continue
            p = Position(tuple(v - 8 for v in row['board']))
            terminal = adjudicate(p)
            if terminal is not None:
                continue
            counts[row['canonical']] += 1
            yield row, p
            count += 1
            if count >= limit:
                self.selection_progress['stop_reason'] = 'batch_limit'
                return


@contextmanager
def member_arrays(archive, member, cfg, scratch):
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    path = scratch / ('member-' + str(member['id']) + '-' + uuid.uuid4().hex + '.npz')
    try:
        with zipfile.ZipFile(archive) as source:
            info = source.getinfo(member['name'])
            if info.file_size != member['bytes'] or info.CRC != member['crc']:
                raise ValueError('member central-directory identity changed')
            with source.open(info) as stream, path.open('wb') as destination:
                shutil.copyfileobj(stream, destination, 1024 * 1024)
        yield numeric_arrays(path, cfg['max_rows_per_member']), sha256_file(path)
    finally:
        path.unlink(missing_ok=True)


def scan(registry, root, cfg, archive, *, seconds=3600, max_members=0, recover_lock=False):
    registry.validate(root, cfg, archive)
    if registry.get('sealed') is not None:
        return registry.status()
    started = time.monotonic()
    done = 0
    reason = 'complete'
    log = registry.path.with_suffix('.scan.jsonl')
    with exclusive(registry.path, recover_lock):
        for member in registry.db.execute('SELECT * FROM members WHERE done=0 ORDER BY id').fetchall():
            try:
                registry.check_storage(cfg.get('transaction_headroom_bytes', 536870912))
            except StorageBudget:
                reason = 'storage_budget'
                break
            if time.monotonic() - started >= seconds or (max_members and done >= max_members):
                reason = 'run_budget'
                break
            begin = time.monotonic()
            try:
                with member_arrays(archive, member, cfg, registry.path.parent / 'scratch') as (arrays, sha):
                    stats = registry.ingest(member, arrays, sha)
            except StorageBudget:
                reason = 'storage_budget_rolled_back_member'
                break
            event = {'member': member['name'], 'ordinal': member['id'], 'stats': stats,
                     'seconds': time.monotonic() - begin, 'database_bytes': registry.path.stat().st_size}
            with log.open('a') as stream:
                stream.write(canonical_json(event) + '\n')
            done += 1
            print(canonical_json(event), flush=True)
    return {**registry.status(), 'stop_reason': reason, 'elapsed_seconds': time.monotonic() - started}


def prepare_tasks(registry, archive, cfg, *, limit, after='', per_component=256):
    """Recheck chosen raw rows, then construct explicitly new initial-state tasks."""
    seal = registry.get('sealed')
    if seal is None:
        raise ValueError('unsealed registry cannot produce TRAIN requests')
    selected = list(registry.selected(limit, after, per_component))
    by_member = {}
    for row, p in selected:
        by_member.setdefault(row['member'], []).append((row, p))
    tasks = {}
    for member_id, items in by_member.items():
        member = registry.db.execute('SELECT * FROM members WHERE id=?', (member_id,)).fetchone()
        with member_arrays(archive, member, cfg, registry.path.parent / 'scratch') as (arrays, sha):
            if sha != member['sha256']:
                raise ValueError('selected raw member SHA256 changed')
            for row, p in items:
                index = row['row']
                obs = decode_row(RawRow(arrays[0][index].tobytes(), tuple(map(float, arrays[1][index])),
                                        tuple(map(float, arrays[2][index]))))
                game = registry.db.execute('SELECT key,canonical,protected FROM games WHERE id=?', (row['game'],)).fetchone()
                family = board_family(obs.board, 0, 'draw', 'none')
                if (not obs.standard_inventory or obs.board != p.board or family != row['family'].hex()
                        or obs.game_hash != game['key'].hex() or game['protected']
                        or hashlib.sha256(row['board']).digest() != row['key']):
                    raise ValueError('selected candidate differs from sealed source/graph')
                if adjudicate(p) is not None or independent_outcome(p.to_dict()) is not None:
                    raise ValueError('optimization request must be independently nonterminal')
                candidate = 'npz:' + sha + ':' + str(index)
                task = {'schema': TASK_SCHEMA, 'role': 'train',
                    'group_id': 'npz-component:' + seal['sha256'] + ':' + game['canonical'].hex(),
                    'request': {'id': candidate, 'initial': p.to_dict(), 'moves': [], 'mode': 'root', 'visits': 64},
                    'position': p.to_dict(), 'position_sha256': position_hash(p),
                    'provenance': {'source': 'katago-animalchess-npz-restart',
                        'source_game_id': 'katago-animalchess:game:' + obs.game_hash,
                        'candidate_id': candidate, 'original_role': 'train', 'sample_kind': 'restart-anchor',
                        'archive_sha256': cfg['archive_sha256_from_prior_verification'],
                        'source_revision': cfg['source_revision'], 'archive_member': member['name'],
                        'npz_sha256': sha, 'row_zero_based': index, 'registry_state_key': row['key'].hex(),
                        'family': family, 'seal_sha256': seal['sha256'],
                        'protection_sha256': seal['protection_sha256'], 'restart_policy': POLICY,
                        'history_origin': 'explicit-new-initial-board', 'original_history_available': False,
                        'original_ply': None, 'original_no_capture': None, 'original_side_absolute': None,
                        'source_stage': obs.stage, 'stage1_selection_removed': bool(obs.stage),
                        'source_chosen_square': obs.chosen_square, 'source_turn_index': obs.turn_index,
                        'source_common_globals': list(obs.common_globals),
                        'source_collection_start_index': float(arrays[2][index, 53]),
                        'source_generation_mode': float(arrays[2][index, 55]),
                        'source_initial_turn_metadata': float(arrays[2][index, 56]),
                        'source_rules': {'scoring': obs.scoring, 'draw': obs.draw, 'loop': obs.loop},
                        'source_utility': float(arrays[1][index, 25]),
                        'source_labels_reused': False, 'occurrences': row['occurrences'],
                        'observed_stage_mask': row['stage_mask']}}
                checked_task(task)
                existing = registry.db.execute('SELECT task_sha256 FROM prepared_proofs WHERE key=?',
                                               (row['key'],)).fetchone()
                task_sha = digest(task)
                if existing is not None and existing[0] != task_sha:
                    raise ValueError('prepared proof changed for the same sealed state')
                registry.db.execute('INSERT OR IGNORE INTO prepared_proofs VALUES(?,?)', (row['key'], task_sha))
                tasks[row['key']] = task
    for row, _ in selected:
        yield tasks[row['key']]


def validate_task(registry, task):
    """Registry authority cannot be replaced by caller-provided TRAIN metadata."""
    seal = registry.get('sealed')
    proof = task['provenance']
    if seal is None or proof.get('seal_sha256') != seal['sha256']:
        raise ValueError('task does not belong to the sealed registry')
    key = bytes.fromhex(proof['registry_state_key'])
    prepared = registry.db.execute('SELECT task_sha256 FROM prepared_proofs WHERE key=?', (key,)).fetchone()
    if prepared is None or prepared[0] != digest(task):
        raise ValueError('complete request/provenance differs from its verified preparation proof')
    row = registry.db.execute('SELECT s.*,g.key AS game_key,g.canonical,g.protected,m.name,m.sha256 '
                             'FROM states s JOIN games g ON s.game=g.id JOIN members m ON s.member=m.id '
                             'WHERE s.key=?', (key,)).fetchone()
    if row is None or row['protected'] or proof['source_game_id'] != 'katago-animalchess:game:' + row['game_key'].hex():
        raise ValueError('protected or unknown source game/state')
    p = Position(tuple(v - 8 for v in row['board']))
    expected_id = 'npz:' + row['sha256'] + ':' + str(row['row'])
    if (task['position'] != p.to_dict() or task['request'] != {'id': expected_id, 'initial': p.to_dict(),
            'moves': [], 'mode': 'root', 'visits': 64}
            or task['group_id'] != 'npz-component:' + seal['sha256'] + ':' + row['canonical'].hex()
            or proof['candidate_id'] != expected_id or proof['archive_member'] != row['name']
            or proof['npz_sha256'] != row['sha256'] or proof['row_zero_based'] != row['row']
            or proof['family'] != row['family'].hex() or proof['restart_policy'] != POLICY
            or proof['protection_sha256'] != seal['protection_sha256']
            or adjudicate(p) is not None):
        raise ValueError('task request/provenance differs from frozen registry')
    checked_task(task)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/data/npz-recovery-v1.json')
    parser.add_argument('--archive', default='../references/research/datasets/katago-animalchess-2025/selfplay.zip')
    parser.add_argument('--db', default='artifacts/data/npz-recovery/v1/registry.sqlite3')
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('init'); sub.add_parser('status'); sub.add_parser('seal')
    scanner = sub.add_parser('scan')
    scanner.add_argument('--seconds', type=float, default=3600)
    scanner.add_argument('--max-members', type=int, default=0)
    scanner.add_argument('--recover-lock', action='store_true')
    prepare = sub.add_parser('prepare')
    prepare.add_argument('--limit', type=int, default=2000)
    prepare.add_argument('--after', default='')
    prepare.add_argument('--per-component', type=int, default=256)
    prepare.add_argument('--output', required=True)
    enqueue = sub.add_parser('enqueue')
    enqueue.add_argument('--tasks', required=True)
    enqueue.add_argument('--labels-db', default='artifacts/data/npz-recovery/v1/labels.sqlite3')
    enqueue.add_argument('--teacher', default='configs/experiments/teacher-v2-v1.json')
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    os.chdir(root)
    cfg = json.loads(Path(args.config).read_text())
    if args.action == 'scan' and (not 0 < args.seconds <= 3600 or args.max_members < 0):
        parser.error('seconds in (0,3600], max-members >=0')
    path = Path(args.db)
    if args.action != 'init' and not path.is_file():
        parser.error('initialize registry first')
    if args.action == 'init':
        if path.exists():
            parser.error('refuse to replace an existing registry')
        protection = build_protection(root, cfg['protection'])
        temporary = path.with_name('.' + path.name + '-' + uuid.uuid4().hex + '.initializing')
        try:
            with Registry(temporary) as registry:
                result = registry.initialize(root, cfg, args.archive, protection)
            os.link(temporary, path)
        except BaseException:
            raise
        finally:
            temporary.unlink(missing_ok=True)
            Path(str(temporary) + '-journal').unlink(missing_ok=True)
    else:
        readonly = args.action in ('status', 'enqueue')
        with Registry(path, readonly) as registry:
            if args.action == 'status':
                result = registry.status()
            elif args.action == 'scan':
                result = scan(registry, root, cfg, args.archive, seconds=args.seconds,
                              max_members=args.max_members, recover_lock=args.recover_lock)
            else:
                registry.validate(root, cfg, args.archive)
                if args.action == 'seal':
                    with exclusive(registry.path):
                        result = registry.seal()
                elif args.action == 'prepare':
                    with registry.transaction():
                        result = immutable_jsonl(args.output, prepare_tasks(registry, args.archive, cfg,
                            limit=args.limit, after=args.after, per_component=args.per_component))
                        registry.check_storage()
                    result['selection'] = registry.selection_progress
                    result['last_state_key'] = registry.selection_progress['last_state_key']
                else:
                    _, spec = teacher_binding(root, args.teacher)
                    with LabelStore(args.labels_db) as store:
                        def verified():
                            for task in jsonl(args.tasks):
                                validate_task(registry, task)
                                yield task
                        result = enqueue_tasks(store, verified(), spec)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
