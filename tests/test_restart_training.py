"""Independent risks of cross-domain sampling and request nesting."""
import copy
import unittest

import torch

from jungle_nnue.data.supervision_study import group_mass
from jungle_nnue.restart_training import check_nested, sample_schedule, check_isolation


class RestartTrainingTests(unittest.TestCase):
    def test_domain_mass_and_paired_natural_stream(self):
        # Two unequal-sized components; the first has internal weights 1:3.
        natural = [{'group_id': 'a', 'weight': 1}, {'group_id': 'a', 'weight': 3},
                   {'group_id': 'b', 'weight': 99}]
        restart = [{'group_id': str(i), 'weight': 1} for i in range(101)]
        self.assertEqual(group_mass(natural), [.125, .375, .5])
        n, absent = sample_schedule(natural, None, 7, 2000)
        a, r = sample_schedule(natural, restart, 7, 2000)
        b, _ = sample_schedule(natural, restart[:20], 7, 2000)
        self.assertIsNone(absent)
        self.assertTrue(torch.equal(a, n[:, :48]))
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(r.numel() / (a.numel() + r.numel()), .25)
        for actual, expected in zip(torch.bincount(a.flatten()).double() / a.numel(), [.125, .375, .5]):
            self.assertAlmostEqual(float(actual), expected, delta=.007)

    def test_nested_by_request_not_file_prefix_and_reject_label_change(self):
        small = [{'request_key': 'b', 'target_wld': [0., 0., 1.]}]
        large = [{'request_key': 'a', 'target_wld': [1., 0., 0.]}, *copy.deepcopy(small)]
        check_nested(small, large)
        large[-1]['target_wld'] = [0., 1., 0.]
        with self.assertRaisesRegex(ValueError, 'state/label/provenance'):
            check_nested(small, large)
        with self.assertRaisesRegex(ValueError, 'uniquely nested'):
            check_nested(small, small + small)

    def test_board_overlap_despite_different_identity_namespaces(self):
        def row(name, index):
            board = [0] * 63; board[index] = 1
            return {'id': name, 'episode_id': name, 'group_id': name, 'board': board,
                    'rules': {'scoring': 0, 'draw': 'draw', 'loop': 'none'}}
        rows = {'natural': [row('n', 7)], 'dev': [row('d', 21)],
                'r10000': [row('r', 13)]}
        # 7 and 13 are horizontal reflections.
        with self.assertRaisesRegex(ValueError, 'board/mirror overlap'):
            check_isolation(rows)


if __name__ == '__main__':
    unittest.main()
