"""Cross-device source/label identity and safe, nested import boundaries."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.label_store import canonical_json, request_key
from jungle_nnue.data.labeled_transfer import run
from jungle_nnue.data.research import row_family
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.game import position_hash
from jungle_nnue.engine.rules import initial_position


class LabeledTransferTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.spec = {'schema': 'jungle-standard-teacher-spec-v1',
            'target': 'source-root-search-wld-stm', 'order': ['W', 'L', 'D'],
            'rules': 'scoring0-DRAW-NONE-400-200', 'source_revision': 'revision',
            'model_sha256': 'model', 'pv_auditor_sha256': 'auditor',
            'backend': 'cuda', 'precision': 'fp32', 'binary_sha256': 'CUDA-binary',
            'build_sha256': 'CUDA-build', 'device_index': 0}
        self.mac = {**self.spec, 'backend': 'eigen', 'binary_sha256': 'Mac-binary', 'build_sha256': 'Mac-build'}
        self.tasks = [self.task(i) for i in range(6)]
        self.rows = [self.row(t, i) for i, t in enumerate(self.tasks)]
        self.cfg = {'schema': 'jungle-labeled-transfer-import-v1', 'record_date': '2026-12-05',
            'inputs': {}, 'seal_sha256': 'seal', 'protection_sha256': 'protection',
            'expected_rows': 6, 'subset_rows': 2, 'subset_salt': 'test-salt',
            'remote_plan_sha256': 'remote-plan-unavailable', 'output': 'output/v1'}
        self.bind('tasks', 'source/tasks.jsonl', b''.join((canonical_json(t) + '\n').encode() for t in self.tasks))
        self.bind('mac_teacher_spec', 'source/mac.json', canonical_json(self.mac).encode())
        manifest = {'schema': 'jungle-label-request-transfer-bundle-v1', 'rows': 6,
            'role': 'train', 'seal_sha256': 'seal', 'protection_sha256': 'protection',
            'restart_policy': 'standard-board-restart-400-200-v1', 'mode': 'root', 'visits': 64,
            'files': [{'path': filename, 'sha256': self.cfg['inputs'][name]['sha256'],
                       'bytes': self.cfg['inputs'][name]['bytes']}
                      for name, filename in [('tasks', 'tasks.jsonl'), ('mac_teacher_spec', 'mac-teacher-spec.json')]]}
        self.bind('source_manifest', 'source/manifest.json', canonical_json(manifest).encode())
        self.bind('source_prepare_plan', 'source/prepare.json', canonical_json({
            'schema': 'jungle-label-request-transfer-plan-v1', 'target_rows': 6}).encode())
        for name, removed in [('natural', []), ('dev', [0, 1]), ('r10000', [0, 1, 2])]:
            t = self.task(10, removed=removed)
            t['request']['id'] = t['provenance']['candidate_id'] = name
            t['group_id'] = 'g0' if name == 'r10000' else name + '-group'
            t['provenance']['source_game_id'] = name + '-game'
            row = self.row(t, 10)
            row['split'] = 'dev' if name == 'dev' else 'train'
            self.bind(name, name + '.jsonl', (canonical_json(row) + '\n').encode(), rows=1)
        self.write_zip()
        self.protocol = self.root / 'protocol.json'

    def position(self, removed):
        p = initial_position()
        board = list(p.board)
        occupied = [i for i, v in enumerate(board) if v]
        for index in removed:
            board[occupied[index]] = 0
        return replace(p, board=tuple(board))

    def task(self, i, removed=None):
        p = self.position([i] if removed is None else removed)
        proof = {'source': 'npz', 'source_game_id': 'game' + str(i), 'candidate_id': 'candidate' + str(i),
            'registry_state_key': hashlib.sha256(bytes(v + 8 for v in p.board)).hexdigest(), 'family': row_family(observation(p)),
            'original_role': 'train', 'seal_sha256': 'seal', 'protection_sha256': 'protection',
            'restart_policy': 'standard-board-restart-400-200-v1', 'source_labels_reused': False,
            'source_stage': i % 2, 'stage1_selection_removed': bool(i % 2), 'sample_kind': 'restart-anchor',
            'history_origin': 'explicit-new-initial-board',
            'original_history_available': False, 'original_ply': None, 'original_no_capture': None,
            'original_side_absolute': None}
        return {'schema': 'jungle-label-task-v1', 'role': 'train', 'group_id': 'g' + str(i),
            'position': p.to_dict(), 'position_sha256': position_hash(p), 'provenance': proof,
            'request': {'id': proof['candidate_id'], 'initial': p.to_dict(), 'moves': [], 'mode': 'root', 'visits': 64}}

    def row(self, task, ordinal):
        from jungle_nnue.engine.rules import Position
        p = Position.from_dict(task['position'])
        key = request_key(task['request'], self.spec)
        return {**observation(p), 'dataset_schema': 'jungle-standard-teacher-row-v1',
            'id': task['provenance']['candidate_id'], 'group_id': task['group_id'],
            'episode_id': task['provenance']['source_game_id'], 'split': 'train',
            'position': task['position'], 'position_sha256': task['position_sha256'],
            'provenance': {**task['provenance'], 'position': task['position'], 'position_sha256': task['position_sha256']},
            'request': task['request'], 'request_key': key, 'teacher_spec': deepcopy(self.spec),
            'target_wld': [.123456789, .6, .276543211], 'weight': 1.,
            'teacher': {'target': 'frozen-native-teacher', 'visits': 64, 'response_id': key[:20] + '@token'},
            'sample_kind': 'restart-anchor', 'parent_id': None, 'move': None, 'transfer_ordinal': ordinal,
            'transfer_manifest_sha256': 'filled-by-write-zip', 'extra_original_field': {'retain': 'unchanged'}}

    def bind(self, key, name, payload, **extras):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        self.cfg['inputs'][key] = {'path': name, 'sha256': sha256_file(path), 'bytes': len(payload), **extras}

    def write_zip(self, rows=None, change_manifest=None, extra=None):
        rows = deepcopy(self.rows if rows is None else rows)
        for row in rows:
            row['transfer_manifest_sha256'] = self.cfg['inputs']['source_manifest']['sha256']
        # Deliberately use noncanonical spacing and reverse archive order. The
        # importer must preserve every byte inside a row and use transfer order.
        payload = b''.join((json.dumps(r, sort_keys=False, separators=(', ', ': ')) + '\n').encode() for r in reversed(rows))
        manifest = {'schema': 'jungle-labeled-transfer-export-v1', 'complete': True, 'rows': 6, 'expected_rows': 6,
            'binding': {'schema': 'jungle-label-transfer-binding-v1', 'manifest_sha256': self.cfg['inputs']['source_manifest']['sha256'],
                'tasks_sha256': self.cfg['inputs']['tasks']['sha256'], 'seal_sha256': 'seal', 'rows': 6,
                'plan_sha256': self.cfg['remote_plan_sha256'], 'teacher_spec': self.spec},
            'files': [{'file': 'labels.jsonl', 'sha256': hashlib.sha256(payload).hexdigest(), 'rows': len(rows)}]}
        if change_manifest:
            change_manifest(manifest)
        path = self.root / 'exports.zip'
        with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_STORED) as archive:
            archive.writestr('exports/', b'')
            archive.writestr('exports/manifest.json', canonical_json(manifest))
            archive.writestr('exports/labels.jsonl', payload)
            if extra:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', UserWarning)
                    archive.writestr(extra, b'{}\n')
        self.cfg['inputs']['exports_zip'] = {'path': 'exports.zip', 'sha256': sha256_file(path), 'bytes': path.stat().st_size}
        return rows, payload

    def execute(self):
        self.protocol.write_text(canonical_json(self.cfg))
        with patch('jungle_nnue.data.labeled_transfer.committed_config', return_value=self.cfg), \
             patch('jungle_nnue.data.labeled_transfer.provenance', return_value={'git_head': 'test'}):
            return run(self.root, self.protocol)

    def test_source_preserving_nested_subset_and_explicit_missing_certification(self):
        rows, raw = self.write_zip()
        before = {k: sha256_file(self.root / v['path']) for k, v in self.cfg['inputs'].items()}
        result = self.execute()
        output = self.root / self.cfg['output']
        full = (output / 'c6.jsonl').read_bytes().splitlines(keepends=True)
        small = (output / 'c2.jsonl').read_bytes().splitlines(keepends=True)
        self.assertEqual(full, list(reversed(raw.splitlines(keepends=True))))
        ids = sorted((r['id'] for r in rows), key=lambda c: hashlib.sha256(('test-salt:' + c).encode()).digest())[:2]
        self.assertEqual(small, [line for line in full if json.loads(line)['id'] in ids])
        self.assertEqual(json.loads((output / 'teacher-spec.json').read_text()), self.spec)
        audit = json.loads((output / 'data-audit.json').read_text())
        self.assertTrue(result['ready_for_exploratory_training'])
        self.assertFalse(audit['raw_responses_available'])
        self.assertFalse(audit['native_labels_independently_reaudited'])
        self.assertFalse(audit['remote_plan_available'])
        self.assertEqual(audit['transfer_ordinal_base'], 0)
        self.assertEqual(audit['old_restart_group_overlap_allowed_train_only'], 1)
        self.assertEqual(audit['domains']['c6']['zero_restart_counters'], {'ply': 6, 'no_capture': 6})
        self.assertEqual(before, {k: sha256_file(self.root / v['path']) for k, v in self.cfg['inputs'].items()})
        with self.assertRaises(FileExistsError):
            self.execute()

    def test_wrong_original_source_and_request_and_ordinal_fail_closed(self):
        for change in ('source', 'request', 'ordinal', 'binding'):
            rows = deepcopy(self.rows)
            if change == 'source':
                rows[0]['provenance']['source_game_id'] = 'other-source'
            elif change == 'request':
                rows[0]['request']['visits'] = 32
            elif change == 'ordinal':
                rows[0]['transfer_ordinal'] = 5
            mutation = (lambda m: m['binding'].update(tasks_sha256='wrong')) if change == 'binding' else None
            self.write_zip(rows, mutation)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.execute()
            self.assertFalse((self.root / self.cfg['output']).exists())

    def test_duplicate_simplex_spec_and_key_rejected(self):
        for change in ('duplicate', 'simplex', 'nan', 'weight', 'spec', 'key'):
            rows = deepcopy(self.rows)
            if change == 'duplicate': rows[-1] = deepcopy(rows[0])
            elif change == 'simplex': rows[0]['target_wld'] = [.9, .9, .9]
            elif change == 'nan': rows[0]['target_wld'][0] = float('nan')
            elif change == 'weight': rows[0]['weight'] = 2
            elif change == 'spec': rows[0]['teacher_spec']['binary_sha256'] = 'different-backend'
            else: rows[0]['request_key'] = 'wrong-key'
            self.write_zip(rows)
            with self.subTest(change=change), self.assertRaises(ValueError): self.execute()

    def test_unsafe_extra_duplicate_symlink_and_file_hash_rejected(self):
        symlink = zipfile.ZipInfo('exports/link')
        symlink.create_system = 3
        symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
        for extra in ('../escape.jsonl', 'exports/unlisted.jsonl', 'exports/labels.jsonl', symlink):
            self.write_zip(extra=extra)
            with self.subTest(extra=str(extra)), self.assertRaises(ValueError): self.execute()
        self.write_zip(change_manifest=lambda m: m['files'][0].update(sha256='bad'))
        with self.assertRaises(ValueError): self.execute()

    def test_crc_corruption_rejected_even_with_rebound_zip_digest(self):
        self.write_zip()
        path = self.root / 'exports.zip'
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo('exports/labels.jsonl')
            offset = info.header_offset
        data = bytearray(path.read_bytes())
        length = int.from_bytes(data[offset + 26:offset + 28], 'little')
        extra = int.from_bytes(data[offset + 28:offset + 30], 'little')
        data[offset + 30 + length + extra + 100] ^= 1
        path.write_bytes(data)
        self.cfg['inputs']['exports_zip']['sha256'] = sha256_file(path)
        with self.assertRaises((ValueError, zipfile.BadZipFile)): self.execute()

    def test_cross_role_family_or_identity_and_old_restart_state_overlap_rejected(self):
        for role, field in [('dev', 'family'), ('dev', 'group_id'), ('natural', 'episode_id'), ('r10000', 'state')]:
            original = self.cfg['inputs'][role]
            original_payload = (self.root / original['path']).read_bytes()
            row = json.loads(original_payload)
            if field in ('family', 'state'):
                row = deepcopy(self.rows[0])
                row['split'] = 'dev' if role == 'dev' else 'train'
                if field == 'family':
                    row['id'] = 'different-id'
                    row['group_id'] = 'different-group'
                    row['episode_id'] = 'different-episode'
            else:
                row[field] = self.rows[0][field]
            self.bind(role, original['path'], (canonical_json(row) + '\n').encode(), rows=1)
            self.write_zip()
            with self.subTest(role=role, field=field), self.assertRaises(ValueError): self.execute()
            self.bind(role, original['path'], original_payload, rows=1)

    def test_one_based_ordinals_supported_without_reordering_labels(self):
        rows = deepcopy(self.rows)
        for row in rows: row['transfer_ordinal'] += 1
        self.write_zip(rows)
        self.execute()
        audit = json.loads((self.root / self.cfg['output'] / 'data-audit.json').read_text())
        self.assertEqual(audit['transfer_ordinal_base'], 1)


if __name__ == '__main__':
    unittest.main()
