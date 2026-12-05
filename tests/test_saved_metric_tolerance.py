"""Separate float32 probe batches must not weaken saved-data identity checks."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from verify_capacity_restart import compare


class SavedMetricToleranceTests(unittest.TestCase):
    def test_cross_batch_rounding_is_opt_in(self):
        expected = {'metrics': {'cross_entropy': .7574037603762985}, 'rows': 4096}
        actual = {'metrics': {'cross_entropy': .7574037602500494}, 'rows': 4096}
        with self.assertRaises(ValueError):
            compare(actual, expected)
        self.assertLess(compare(actual, expected, tolerance=1e-8), 1e-8)
        actual['metrics']['cross_entropy'] += 1e-6
        with self.assertRaises(ValueError):
            compare(actual, expected, tolerance=1e-8)

    def test_tolerance_retains_inventory_count_and_finiteness_checks(self):
        for actual in ({'rows': 4097, 'kl': .5}, {'rows': 4096},
                       {'rows': 4096, 'kl': float('nan')}):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                compare(actual, {'rows': 4096, 'kl': .5}, tolerance=1e-8)


if __name__ == '__main__':
    unittest.main()
