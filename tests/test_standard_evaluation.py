"""Independent metric weighting and frozen artifact identity risks."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from jungle_nnue.data.development import sha256_file
from jungle_nnue.standard_evaluation import PortableEvaluator, teacher_scores

class StandardEvaluationTests(unittest.TestCase):
    def test_unequal_rows_use_equal_components_and_soft_entropy(self):
        rows = [{'group_id': 'a', 'weight': 1, 'target_wld': [1., 0., 0.]},
                {'group_id': 'a', 'weight': 3, 'target_wld': [0., 1., 0.]},
                {'group_id': 'b', 'weight': 1, 'target_wld': [.5, .5, 0.]}]
        p = [[.8, .1, .1], [.1, .4, .5], [.5, .5, 0.]]
        result = teacher_scores(rows, p)
        self.assertAlmostEqual(result['teacher_kl'], -(math.log(.8)+3*math.log(.4))/8)
        self.assertAlmostEqual(result['teacher_entropy'], math.log(2)/2)
        self.assertEqual(result['components'], 2)

    def test_matching_hash_does_not_allow_wrong_condition_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path = root/'wrong.json'
            path.write_text(json.dumps({'provenance': {'protocol_sha256': 'p', 'condition': 'shared-h64', 'seed': 1729, 'step': 128}}))
            item = {'path': 'wrong.json', 'sha256': sha256_file(path), 'condition': 'f1-h64', 'seed': 1729, 'selected_step': 128}
            with self.assertRaisesRegex(ValueError, 'condition/seed/step'):
                PortableEvaluator(root, item, 'p')

if __name__ == '__main__':
    unittest.main()
