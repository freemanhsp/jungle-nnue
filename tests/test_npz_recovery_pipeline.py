"""Pipeline boundary tests with tiny synthetic archives and no native teacher."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from jungle_nnue.data.label_production import enqueue_tasks, export_rows, immutable_jsonl
from jungle_nnue.data.label_store import LabelStore
from jungle_nnue.data.npz_recovery import Registry, prepare_tasks
from jungle_nnue.data.npz_recovery_pipeline import bind_queue, execute
from jungle_nnue.data.paired_supervision import numeric_arrays
from v201_fixtures import raw_row, write_npz

ROOT = Path(__file__).resolve().parents[1]


class RecoveryPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.npz = self.base / 'fixture.npz'
        write_npz(self.npz, [raw_row()])
        self.archive = self.base / 'archive.zip'
        with zipfile.ZipFile(self.archive, 'w') as archive:
            archive.write(self.npz, 'period/tdata/fixture.npz')
        self.cfg = {'archive_bytes': self.archive.stat().st_size, 'source_revision': 'synthetic-fixture',
            'archive_sha256_from_prior_verification': '0' * 64, 'expected_npz_members': 1,
            'max_member_bytes': 1000000, 'max_rows_per_member': 100, 'decode_chunk_rows': 2,
            'reserve_free_bytes': 0, 'max_registry_bytes': 100000000, 'transaction_headroom_bytes': 0}
        self.db = self.base / 'registry.sqlite3'
        self.labels = self.base / 'labels.sqlite3'
        self.registry = Registry(self.db)
        self.addCleanup(self.registry.db.close)
        self.registry.initialize(ROOT, self.cfg, self.archive,
            {'blocked_games': [], 'blocked_families': [], 'public_families': [], 'inputs': []})

    def seal(self):
        member = self.registry.db.execute('SELECT * FROM members').fetchone()
        import hashlib
        self.registry.ingest(member, numeric_arrays(self.npz), hashlib.sha256(self.npz.read_bytes()).hexdigest())
        self.registry.seal()

    def git(self, arguments, **kwargs):
        return '' if 'status' in arguments else 'synthetic-commit\n'

    def test_budget_stop_never_scores_an_unsealed_dataset(self):
        with patch('jungle_nnue.data.npz_recovery_pipeline.subprocess.check_output', self.git), \
             patch('jungle_nnue.data.npz_recovery_pipeline.work') as native, redirect_stdout(io.StringIO()):
            result = execute(ROOT, self.cfg, self.archive, self.db, self.labels, 'unused.json',
                             self.base / 'budget-stop', scan_seconds=.000001)
        native.assert_not_called()
        self.assertEqual(result['status'], 'scan_budget_or_requested_stop')
        self.assertIsNone(self.registry.get('sealed'))
        self.assertFalse(self.labels.exists())

    def test_queue_requires_verified_provenance_and_same_seal(self):
        self.seal()
        tasks = list(prepare_tasks(self.registry, self.archive, self.cfg, limit=1))
        spec = {'teacher': 'synthetic'}
        with LabelStore(self.labels) as store:
            enqueue_tasks(store, tasks, spec)
            bind_queue(store, self.registry, spec)
            proof = json.loads(store.connection.execute('SELECT provenance_json FROM provenances').fetchone()[0])
            proof['original_history_available'] = True
            store.connection.execute('UPDATE provenances SET provenance_json=?', (json.dumps(proof),))
            with self.assertRaisesRegex(ValueError, 'preparation proof'):
                bind_queue(store, self.registry, spec)
            store.connection.execute("UPDATE metadata SET value=? WHERE key='npz_recovery_seal'", ('another-seal',))
            with self.assertRaisesRegex(ValueError, 'another sealed'):
                bind_queue(store, self.registry, spec)

    def test_teacher_correctness_error_prevents_bulk_enqueue_and_export(self):
        self.seal()
        spec = {'teacher': 'synthetic'}
        failed = {'errors': [{'retryable': False, 'error': 'synthetic audit failure'}],
                  'completed': 0, 'teacher_calls': 1}
        with patch('jungle_nnue.data.npz_recovery_pipeline.subprocess.check_output', self.git), \
             patch('jungle_nnue.data.npz_recovery_pipeline.teacher_binding', return_value=({}, spec)), \
             patch('jungle_nnue.data.npz_recovery_pipeline.work', return_value=failed) as native, \
             patch('jungle_nnue.data.npz_recovery_pipeline.verify_store') as verify, redirect_stdout(io.StringIO()):
            result = execute(ROOT, self.cfg, self.archive, self.db, self.labels, 'synthetic.json',
                             self.base / 'teacher-stop', label_target=10)
        self.assertEqual(result['status'], 'teacher_gate_failed')
        self.assertEqual(native.call_count, 1)
        verify.assert_not_called()
        self.assertFalse((self.base / 'teacher-stop/train-labeled.jsonl').exists())
        self.assertFalse(any(s['stage'] == 'enqueue_target' for s in result['stages']))

    def test_export_is_accepted_by_standard_loader_and_f1_tensor_interface(self):
        self.seal()
        tasks = list(prepare_tasks(self.registry, self.archive, self.cfg, limit=1))
        spec = {'teacher': 'synthetic'}
        with LabelStore(self.labels) as store:
            enqueue_tasks(store, tasks, spec)
            claim = store.claim('synthetic-fixture', lease_seconds=10)
            # Only format integration; this is not a genuine teacher response.
            store.complete(claim['request_key'], claim['token'], {'id': tasks[0]['request']['id']},
                           {'origin': 'synthetic-format-fixture'}, [.125, .625, .25])
            proof = immutable_jsonl(self.base / 'train.jsonl', export_rows(store))
        from jungle_nnue.leaf_transfer_training import read_rows
        from jungle_nnue.training import tensors
        rows = read_rows(self.base, {**proof, 'path': 'train.jsonl'}, 'train')
        inputs, targets, weights = tensors(rows)
        self.assertEqual(targets.tolist(), [[.125, .625, .25]])
        self.assertEqual(len(inputs[0]), 1)
        self.assertEqual(weights.tolist(), [1.])


if __name__ == '__main__':
    unittest.main()
