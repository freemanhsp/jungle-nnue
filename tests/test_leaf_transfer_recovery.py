import gzip
import json
from pathlib import Path
import tempfile
import unittest

from jungle_nnue.leaf_transfer_recovery import inventory, saved_predictions


class SavedConfirmationRecovery(unittest.TestCase):
    def test_incomplete_or_extra_prediction_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root / 'predictions').mkdir()
            models = [{'condition': 'a', 'seed': 1729}, {'condition': 'b', 'seed': 1729}]
            for m in models:
                (root / 'predictions' / (m['condition'] + '-seed1729.json.gz')).touch()
            self.assertEqual(inventory({'models': models}, models, root), [('a', 1729), ('b', 1729)])
            with self.assertRaisesRegex(ValueError, 'frozen order'):
                inventory({'models': models}, models[:-1], root)
            (root / 'predictions/extra.json.gz').touch()
            with self.assertRaisesRegex(ValueError, 'inventory differs'):
                inventory({'models': models}, models, root)

    def test_saved_row_identity_and_exact_terminal_value_are_required(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'saved.json.gz'
            rows = [{'id': 'a', 'terminal': True, 'target_wld': [0., 0., 1.]}]
            def save(ids, p):
                with gzip.open(path, 'wt') as stream:
                    json.dump({'ids': ids, 'probabilities': p}, stream)
            save(['a'], [[0., 0., 1.]])
            self.assertEqual(saved_predictions(path, rows).tolist(), [[0., 0., 1.]])
            save(['b'], [[0., 0., 1.]])
            with self.assertRaisesRegex(ValueError, 'membership changed'):
                saved_predictions(path, rows)
            save(['a'], [[.1, 0., .9]])
            with self.assertRaisesRegex(ValueError, 'terminal prediction changed'):
                saved_predictions(path, rows)
