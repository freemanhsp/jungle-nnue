"""New risks: task replay/role boundary, root WLD and immutable budget exports."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.data.label_production import checked_task, exact_terminal, audit_saved, immutable_jsonl, export_rows
from jungle_nnue.data.label_store import LabelStore
from jungle_nnue.engine.game import position_hash
from jungle_nnue.engine.rules import initial_position


class LabelProductionTests(unittest.TestCase):
    def task(self):
        p = initial_position()
        return {'schema': 'jungle-label-task-v1', 'role': 'train', 'group_id': 'g',
                'request': {'id': 'a', 'initial': p.to_dict(), 'moves': [], 'mode': 'root', 'visits': 64},
                'position': p.to_dict(), 'position_sha256': position_hash(p),
                'provenance': {'source': 'test', 'source_game_id': 'g', 'candidate_id': 'a'}}

    def test_foreign_candidates_missing_history_and_protected_roles_rejected(self):
        task = self.task()
        self.assertEqual(checked_task(task), initial_position())
        for change in ('position', 'mode', 'role', 'origin'):
            bad = deepcopy(task)
            if change == 'position': bad['position']['no_capture'] = 1
            elif change == 'mode': bad['request']['mode'] = 'landing'
            elif change == 'role': bad['role'] = 'confirmation'
            else: bad['provenance']['original_role'] = 'dev'
            with self.subTest(change=change), self.assertRaises(ValueError): checked_task(bad)

    def test_root_probability_direction_and_raw_response_binding(self):
        req = self.task()['request']
        response = {'winner': None, 'state': {'side': 1},
                    'search_stages': [{'values': {'white_wld': [.1, .7, .2]}},
                                      {'values': {'white_wld': [.9, .05, .05]}}]}
        with patch('jungle_nnue.data.label_production.audit', return_value={'independent': True}):
            target, evidence = audit_saved(req, response)
        self.assertEqual(target, [.7, .1, .2])
        self.assertEqual(evidence['transport_request'], req)
        with patch('jungle_nnue.data.label_production.audit', side_effect=ValueError('invalid perspective')):
            with self.assertRaises(ValueError): audit_saved(req, response)

    def test_exact_terminal_without_teacher_and_immutable_export(self):
        task = self.task(); p = replace(initial_position(), ply=400)
        task['request']['initial'] = p.to_dict()
        task['position'] = p.to_dict(); task['position_sha256'] = position_hash(p)
        checked_task(task)
        raw, target, evidence = exact_terminal(task['request'], p)
        self.assertEqual(target, [0, 0, 1])
        with tempfile.TemporaryDirectory() as folder, LabelStore(Path(folder) / 'labels.db') as store:
            provenance = {**task['provenance'], 'position': p.to_dict(), 'position_sha256': position_hash(p)}
            for visits in (32, 64):
                req = {**task['request'], 'visits': visits}
                job = store.enqueue(req, {'test': 'teacher'}, provenance, role='train', group_id='g')
                claim = store.claim('test', request_key=job['request_key'])
                store.complete(job['request_key'], claim['token'], raw, evidence, target)
            self.assertEqual(len(list(export_rows(store, 64))), 1)
            output = Path(folder) / 'export.jsonl'
            first = immutable_jsonl(output, export_rows(store, 64))
            with self.assertRaises(FileExistsError): immutable_jsonl(output, [{'changed': True}])
            self.assertEqual(first['rows'], 1)
            self.assertIn('jungle-standard-teacher-row-v1', output.read_text())
            self.assertEqual(len(list(Path(folder).glob('*.part'))), 0)


if __name__ == '__main__':
    unittest.main()
