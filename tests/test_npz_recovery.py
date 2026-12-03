"""Synthetic archive integration risks; no production labels or teacher."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from jungle_nnue.data.katago_v201 import board_family, decode_row
from jungle_nnue.data.label_production import enqueue_tasks
from jungle_nnue.data.label_store import LabelStore
from jungle_nnue.data.npz_recovery import Registry, StorageBudget, prepare_tasks, scan, validate_task
from jungle_nnue.data.paired_supervision import numeric_arrays
from v201_fixtures import raw_row, write_npz

ROOT = Path(__file__).resolve().parents[1]


def row(game=1, extra=None, stage=0, scoring=0):
    value = raw_row(extra)
    g, t = list(value.globals), list(value.targets)
    g[0], g[6], g[7], g[28] = stage, scoring & 1, (scoring >> 1) & 1, 1
    t[41:47] = (game, 0, 0, 0, 0, 0)
    return replace(value, globals=tuple(g), targets=tuple(t))


class NPZRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def registry(self, groups, blocked=(), public=()):
        archive = self.path / 'selfplay.zip'
        with zipfile.ZipFile(archive, 'w') as outer:
            for i, rows in enumerate(groups):
                p = self.path / (str(i) + '.npz')
                write_npz(p, rows)
                outer.write(p, 'period/tdata/' + p.name)
        cfg = {'archive_bytes': archive.stat().st_size, 'source_revision': 'fixture',
               'archive_sha256_from_prior_verification': hashlib.sha256(archive.read_bytes()).hexdigest(),
               'expected_npz_members': len(groups), 'max_member_bytes': 1000000,
               'max_rows_per_member': 100, 'decode_chunk_rows': 2,
               'reserve_free_bytes': 0, 'max_registry_bytes': 100000000, 'transaction_headroom_bytes': 0}
        protection = {'blocked_games': [decode_row(row(g)).game_hash for g in blocked],
                      'blocked_families': [], 'public_families': list(public), 'inputs': []}
        registry = Registry(self.path / 'registry.sqlite3')
        self.addCleanup(registry.db.close)
        registry.initialize(ROOT, cfg, archive, protection)
        return registry, cfg, archive

    def ingest(self, registry, ordinal):
        member = registry.db.execute('SELECT * FROM members WHERE id=?', (ordinal,)).fetchone()
        p = self.path / (str(ordinal - 1) + '.npz')
        return registry.ingest(member, numeric_arrays(p), hashlib.sha256(p.read_bytes()).hexdigest())

    def test_later_stage_rule_and_bad_inventory_bridge_protects_earlier_candidate(self):
        bridge = {6: [(1, 7), (2, 7)]}
        reg, cfg, archive = self.registry([[row(2), row(2, bridge)],
            [row(1, {**bridge, 38: [(1, 7)]}, stage=1, scoring=3)]], blocked=(1,))
        self.ingest(reg, 1)
        with self.assertRaisesRegex(ValueError, 'unsealed'):
            list(prepare_tasks(reg, archive, cfg, limit=10))
        with self.assertRaisesRegex(ValueError, 'all bound'):
            reg.seal()
        self.ingest(reg, 2)
        result = reg.seal()['sealed']
        self.assertEqual(result['candidate_boards'], 1)
        self.assertEqual(result['unprotected_candidate_boards'], 0)
        self.assertEqual(result['raw_game_count'], 2)
        self.assertEqual(list(reg.selected(10)), [])
        with self.assertRaisesRegex(ValueError, 'sealed'):
            self.ingest(reg, 1)

    def test_explicit_public_board_is_not_a_candidate_or_connection(self):
        public_row = row(1)
        family = board_family(decode_row(public_row).board, 0, 'draw', 'none')
        different = {6: [(0, 7)]}
        reg, cfg, archive = self.registry([[public_row, row(2), row(2, different)]],
                                         blocked=(1,), public=(family,))
        self.ingest(reg, 1)
        sealed = reg.seal()['sealed']
        self.assertEqual(sealed['unprotected_candidate_boards'], 1)
        self.assertEqual(reg.get('totals')['public_observations'], 2)
        tasks = list(prepare_tasks(reg, archive, cfg, limit=10))
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]['provenance']['source_game_id'],
                         'katago-animalchess:game:' + decode_row(row(2)).game_hash)

    def test_member_transaction_rolls_back_and_scan_resumes_exactly(self):
        reg, cfg, archive = self.registry([[row(2)], [row(3, {6: [(0, 7)]})]])
        reg.db.execute("CREATE TRIGGER stop_member BEFORE UPDATE ON members BEGIN SELECT RAISE(ABORT,'injected'); END")
        with self.assertRaisesRegex(Exception, 'injected'):
            self.ingest(reg, 1)
        self.assertEqual(reg.db.execute('SELECT COUNT(*) FROM states').fetchone()[0], 0)
        self.assertEqual(reg.db.execute('SELECT COUNT(*) FROM games').fetchone()[0], 0)
        self.assertEqual(reg.status()['members_done'], 0)
        reg.db.execute('DROP TRIGGER stop_member')
        first = scan(reg, ROOT, cfg, archive, seconds=10, max_members=1)
        self.assertEqual(first['members_done'], 1)
        second = scan(reg, ROOT, cfg, archive, seconds=10)
        self.assertEqual(second['members_done'], 2)
        self.assertEqual(second['observations'], 2)
        self.assertEqual(scan(reg, ROOT, cfg, archive, seconds=10)['observations'], 2)
        reg.seal()
        altered = dict(cfg, source_revision='changed')
        with self.assertRaisesRegex(ValueError, 'config changed'):
            reg.validate(ROOT, altered, archive)
        import os
        os.utime(archive, ns=(archive.stat().st_atime_ns, archive.stat().st_mtime_ns + 1000000))
        with self.assertRaisesRegex(ValueError, 'identity changed'):
            reg.validate(ROOT, cfg, archive)

    def test_restart_provenance_nested_batches_and_cache_identity(self):
        extras = [{6: [(x, 7)], 38: [(x, 7)]} for x in (0, 1, 2)]
        reg, cfg, archive = self.registry([[row(2, e, stage=1, scoring=2) for e in extras]])
        self.ingest(reg, 1)
        reg.seal()
        small = list(prepare_tasks(reg, archive, cfg, limit=1))
        large = list(prepare_tasks(reg, archive, cfg, limit=3))
        self.assertEqual(small, large[:1])
        for task in large:
            validate_task(reg, task)
            self.assertEqual(task['position']['ply'], 0)
            self.assertEqual(task['position']['no_capture'], 0)
            self.assertEqual(task['request']['moves'], [])
            self.assertTrue(task['provenance']['stage1_selection_removed'])
            self.assertIsNone(task['provenance']['original_ply'])
            self.assertFalse(task['provenance']['source_labels_reused'])
        with LabelStore(self.path / 'labels.sqlite3') as store:
            self.assertEqual(enqueue_tasks(store, large, {'teacher': 'fixture'})['new_jobs'], 3)
            self.assertEqual(enqueue_tasks(store, small, {'teacher': 'fixture'})['existing_jobs'], 1)
        for field, value in [('group_id', 'invented'), ('role', 'dev')]:
            forged = {**large[0], field: value}
            with self.assertRaises(ValueError):
                validate_task(reg, forged)
        forged = json.loads(json.dumps(large[0]))
        forged['provenance']['source_game_id'] = 'new-name'
        with self.assertRaises(ValueError):
            validate_task(reg, forged)
        for field, value in [('source', 'invented'), ('original_ply', 17),
                             ('original_history_available', True), ('source_labels_reused', True)]:
            forged = json.loads(json.dumps(large[0]))
            forged['provenance'][field] = value
            with self.assertRaisesRegex(ValueError, 'preparation proof'):
                validate_task(reg, forged)

    def test_storage_failure_rolls_back_member_and_blocks_seal(self):
        reg, cfg, _ = self.registry([[row(2)]])
        reg.set('config', {**cfg, 'max_registry_bytes': 1})
        with self.assertRaises(StorageBudget):
            self.ingest(reg, 1)
        self.assertEqual(reg.status()['members_done'], 0)
        self.assertEqual(reg.db.execute('SELECT COUNT(*) FROM states').fetchone()[0], 0)
        reg.set('config', cfg)
        self.ingest(reg, 1)
        reg.set('config', {**cfg, 'max_registry_bytes': 1})
        with self.assertRaises(StorageBudget):
            reg.seal()
        self.assertIsNone(reg.get('sealed'))

    def test_invalid_observation_stops_whole_member(self):
        bad = row(3)
        g = list(bad.globals); g[0] = .5
        reg, _, _ = self.registry([[row(2), replace(bad, globals=tuple(g))]])
        with self.assertRaisesRegex(ValueError, 'incomplete association'):
            self.ingest(reg, 1)
        self.assertEqual(reg.status()['members_done'], 0)
        self.assertEqual(reg.db.execute('SELECT COUNT(*) FROM families').fetchone()[0], 0)


if __name__ == '__main__':
    unittest.main()
