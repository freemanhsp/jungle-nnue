"""Small real-SQLite checks for independent persistence and isolation risks."""

from copy import deepcopy
from pathlib import Path
import sqlite3
import tempfile
import unittest

from jungle_nnue.data.label_store import LabelStore, StaleClaim, StoreConflict, request_key


REQUEST = {'id': 'candidate-1', 'initial': {'side': 1, 'board': [1, -1],
           'history': ['state-a'], 'no_capture': 0}, 'moves': [], 'visits': 64, 'mode': 'root'}
TEACHER = {'protocol': 'sha256-protocol', 'build': 'sha256-build', 'target': 'root-stm-WLD'}
PROVENANCE = {'source': 'local-standard', 'source_game_id': 'game-1',
              'candidate_id': 'candidate-1', 'raw_sha256': 'original-content-hash'}


class LabelStoreTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / 'labels.sqlite'
        self.store = LabelStore(self.path)

    def tearDown(self):
        self.store.close()
        self.folder.cleanup()

    def enqueue(self, request=None, teacher=None, provenance=None, **kwargs):
        return self.store.enqueue(request or REQUEST, teacher or TEACHER, provenance or PROVENANCE,
                                  role=kwargs.pop('role', 'train'),
                                  group_id=kwargs.pop('group_id', 'group-1'), **kwargs)

    def test_full_semantic_identity_and_transport_id_reuse(self):
        original = self.enqueue()
        alias = deepcopy(REQUEST); alias['id'] = 'different-transport-id'
        self.assertEqual(original['request_key'], request_key(alias, TEACHER))
        self.assertFalse(self.enqueue(alias)['created'])
        variants = []
        for field, value in [('side', -1), ('history', ['state-b']), ('no_capture', 1)]:
            variant = deepcopy(REQUEST); variant['initial'][field] = value
            variants.append(request_key(variant, TEACHER))
        variant = deepcopy(REQUEST); variant['moves'] = [[0, 1]]
        variants.append(request_key(variant, TEACHER))
        variant = deepcopy(REQUEST); variant['visits'] = 32
        variants.append(request_key(variant, TEACHER))
        variant = deepcopy(REQUEST); variant['mode'] = 'recommend'
        variants.append(request_key(variant, TEACHER))
        variants.append(request_key(REQUEST, {**TEACHER, 'build': 'other-build'}))
        self.assertEqual(len(set([original['request_key'], *variants])), 8)
        self.assertEqual(self.store.get(original['request_key'])['request'], REQUEST)
        with self.assertRaises(ValueError):
            request_key(REQUEST, {**TEACHER, 'nonfinite': float('nan')})

    def test_duplicate_provenance_and_cross_role_group_conflicts_are_atomic(self):
        original = self.enqueue()
        duplicate = self.enqueue()
        self.assertFalse(duplicate['provenance_added'])
        alias = {**PROVENANCE, 'source': 'another-source', 'source_game_id': 'alias-game'}
        self.assertTrue(self.enqueue(provenance=alias)['provenance_added'])
        self.assertEqual(self.store.stats()['provenances'], 2)
        changed = {**PROVENANCE, 'raw_sha256': 'changed-original'}
        with self.assertRaises(StoreConflict):
            self.enqueue(provenance=changed)
        with self.assertRaises(StoreConflict):
            self.enqueue(provenance={**PROVENANCE, 'candidate_id': 'other'},
                         role='dev', group_id='group-dev')
        with self.assertRaises(StoreConflict):
            self.enqueue(provenance={**alias, 'candidate_id': 'new-alias'}, group_id='group-new')
        new_request = deepcopy(REQUEST); new_request['initial']['side'] = -1
        with self.assertRaises(StoreConflict):
            self.enqueue(new_request, provenance={**PROVENANCE, 'candidate_id': 'other'}, role='dev')
        self.assertEqual(self.store.stats()['total'], 1)
        self.assertEqual(len(self.store.get(original['request_key'])['provenances']), 2)
        # The same immutable candidate may be scored by a different teacher.
        self.assertTrue(self.enqueue(teacher={**TEACHER, 'build': 'teacher-two'})['created'])

    def test_lease_recovery_fences_old_worker_and_competing_connections(self):
        key = self.enqueue(max_attempts=3)['request_key']
        first = self.store.claim('first', lease_seconds=10, now=100)
        with LabelStore(self.path) as second_store:
            self.assertIsNone(second_store.claim('second', now=105))
            self.assertEqual(second_store.recover_expired(now=110), 1)
            second = second_store.claim('second', lease_seconds=10, now=110)
            self.assertNotEqual(first['token'], second['token'])
            self.assertEqual(second['attempts'], 2)
            with self.assertRaises(StaleClaim):
                self.store.complete(key, first['token'], {'ok': True}, {'checked': True}, [.2, .3, .5], now=111)
            with self.assertRaises(StaleClaim):
                self.store.fail(key, first['token'], 'stale error', now=111)
            self.assertEqual(second_store.renew(key, second['token'], lease_seconds=20, now=115), 135)
            second_store.complete(key, second['token'], {'ok': True}, {'checked': True}, [.2, .3, .5], now=130)
        self.assertEqual(self.store.get(key)['status'], 'done')
        self.assertEqual(self.store.stats()['committed_labels'], 1)

    def test_expired_and_failed_attempts_have_finite_retry_limit(self):
        key = self.enqueue(max_attempts=2)['request_key']
        first = self.store.claim('worker', lease_seconds=2, now=0)
        with self.assertRaises(StaleClaim):
            self.store.complete(key, first['token'], {}, {}, [0, 0, 1], now=2)
        second = self.store.claim('replacement', lease_seconds=2, now=2)
        self.assertEqual(second['attempts'], 2)
        self.assertEqual(self.store.fail(key, second['token'], 'bounded failure', now=3), 'failed')
        self.assertIsNone(self.store.claim('third', now=4))
        self.assertEqual(self.store.get(key)['last_error'], 'bounded failure')
        with self.assertRaises(StoreConflict):
            self.enqueue(max_attempts=100)
        # Expiry on the final allowed claim also ends the job.
        request = deepcopy(REQUEST); request['visits'] = 32
        other = self.enqueue(request, max_attempts=1)['request_key']
        self.store.claim('last', lease_seconds=1, now=10)
        self.store.recover_expired(now=11)
        self.assertEqual(self.store.get(other)['status'], 'failed')

    def test_completion_persists_raw_audit_target_and_cannot_be_overwritten(self):
        key = self.enqueue()['request_key']
        claim = self.store.claim('worker', now=100)
        response = ' {"id":"candidate-1", "value":0.25}\n'
        audit = {'replay_steps': 3, 'response_sha256': 'saved-hash'}
        self.store.complete(key, claim['token'], response, audit, [.25, .125, .625], now=101)
        self.store.close()
        self.store = LabelStore(self.path)
        row = self.store.get(key)
        self.assertEqual(row['completion'], {'raw_response': response, 'audit': audit,
                         'target_wld': [.25, .125, .625], 'completed_at': 101.})
        self.assertFalse(self.enqueue()['created'])
        self.assertIsNone(self.store.claim('again', now=102))
        with self.assertRaises(StaleClaim):
            self.store.complete(key, claim['token'], {}, {}, [1, 0, 0], now=102)
        with LabelStore(self.path, readonly=True) as read_only:
            exported = list(read_only.iter_completed(role='train'))
            self.assertEqual(len(exported), 1)
            self.assertEqual(exported[0]['request_key'], key)
            self.assertEqual(list(read_only.iter_completed(role='dev')), [])
            with self.assertRaises(ValueError):
                read_only.recover_expired(now=102)
            with self.assertRaises(ValueError):
                read_only.enqueue(REQUEST, TEACHER, PROVENANCE, role='train', group_id='group-1')
        self.assertEqual(self.store.get(key)['completion'], row['completion'])

    def test_invalid_simplex_or_nonfinite_audit_never_partially_complete(self):
        key = self.enqueue()['request_key']
        claim = self.store.claim('worker', now=10)
        for target in ([float('nan'), 0, 1], [float('inf'), 0, 0], [1.1, -.1, 0],
                       [.2, .3, .4], [True, 0, 0], [1, 0]):
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.store.complete(key, claim['token'], {}, {}, target, now=11)
        with self.assertRaises(ValueError):
            self.store.complete(key, claim['token'], {}, {'bad': float('inf')}, [0, 0, 1], now=11)
        self.assertEqual(self.store.get(key)['status'], 'running')
        self.assertIsNone(self.store.get(key)['completion'])
        self.assertEqual(self.store.stats()['committed_labels'], 0)
        # Fault after the label INSERT but before the job completion UPDATE.
        self.store.connection.execute('''CREATE TEMP TRIGGER interrupt_completion
            BEFORE UPDATE OF status ON jobs WHEN NEW.status='done'
            BEGIN SELECT RAISE(ABORT,'simulated interrupted transaction'); END''')
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.complete(key, claim['token'], {'ok': True}, {'checked': True}, [0, 0, 1], now=12)
        self.assertEqual(self.store.stats()['committed_labels'], 0)
        self.assertEqual(self.store.get(key)['status'], 'running')
        self.store.connection.execute('DROP TRIGGER interrupt_completion')
        self.store.complete(key, claim['token'], {'ok': True}, {'checked': True}, [0, 0, 1], now=12)


if __name__ == '__main__':
    unittest.main()
