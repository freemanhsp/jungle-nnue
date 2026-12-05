"""Risks introduced by the extended data-scale experiment."""
import unittest

import torch

from jungle_nnue.large_data_training import probe_indices, selected_exposure
from jungle_nnue.restart_training import sample_schedule


class ScaleScheduleTests(unittest.TestCase):
    def test_extended_budget_preserves_original_sampling_prefix(self):
        natural = [{'group_id': str(i // 3), 'weight': 1.} for i in range(17)]
        restart = [{'group_id': str(i // 2), 'weight': 1.} for i in range(31)]
        small = sample_schedule(natural, restart, 1729, 7)
        large = sample_schedule(natural, restart, 1729, 29)
        for a, b in zip(small, large):
            self.assertTrue(torch.equal(a, b[:7]))

    def test_exposure_distinguishes_pool_rows_and_seen_components(self):
        rows = {'natural': [{'group_id': 'a'}, {'group_id': 'a'}, {'group_id': 'b'}],
                'restart': [{'group_id': 'x'}, {'group_id': 'y'}, {'group_id': 'y'}]}
        schedules = (torch.tensor([[0, 0], [1, 2]]), torch.tensor([[1, 1], [2, 0]]))
        chosen = selected_exposure(schedules, rows, 1)
        self.assertEqual(chosen['natural']['samples'], 2)
        self.assertEqual(chosen['natural']['unique_rows_seen'], 1)
        self.assertEqual(chosen['natural']['components_seen'], 1)
        self.assertEqual(chosen['restart']['pool_rows'], 3)
        full = selected_exposure(schedules, rows, 2)
        self.assertEqual(full['restart']['unique_rows_seen'], 3)
        self.assertEqual(full['restart']['components_seen'], 2)

    def test_training_probe_never_splits_a_selected_component(self):
        rows = [{'id': str(i), 'group_id': str(i // 3)} for i in range(12)]
        indices = probe_indices(rows, maximum=2)
        self.assertEqual(len(indices), 6)
        chosen = {rows[i]['group_id'] for i in indices}
        self.assertEqual(indices, [i for i, r in enumerate(rows) if r['group_id'] in chosen])
        reversed_rows = list(reversed(rows))
        reverse = probe_indices(reversed_rows, maximum=2)
        self.assertEqual(chosen, {reversed_rows[i]['group_id'] for i in reverse})


if __name__ == '__main__':
    unittest.main()
