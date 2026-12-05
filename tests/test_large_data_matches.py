"""Identity hazards when identical selected models reuse a completed match."""
import copy
import unittest

from jungle_nnue.large_data_matches import comparison_key


class MatchReuseTests(unittest.TestCase):
    def test_reuse_requires_both_states_specs_colors_and_opening_to_match(self):
        cfg = {'players': {
            'short': {'spec': {'kind': 'f1', 'hidden': 64}, 'state_sha256': 'a'},
            'long': {'spec': {'kind': 'f1', 'hidden': 64}, 'state_sha256': 'a'},
            'other': {'spec': {'kind': 'f1', 'hidden': 64}, 'state_sha256': 'b'}}}
        assignment = {'opening_index': 0, 'black': 'short', 'white': 'other'}
        equivalent = {**assignment, 'black': 'long'}
        self.assertEqual(comparison_key(cfg, assignment), comparison_key(cfg, equivalent))
        for altered in ({**assignment, 'opening_index': 1},
                        {**assignment, 'black': 'other', 'white': 'short'},
                        {**assignment, 'white': 'handcrafted'}):
            self.assertNotEqual(comparison_key(cfg, assignment), comparison_key(cfg, altered))
        changed = copy.deepcopy(cfg)
        changed['players']['long']['spec']['hidden'] = 512
        self.assertNotEqual(comparison_key(cfg, assignment), comparison_key(changed, equivalent))


if __name__ == '__main__':
    unittest.main()
