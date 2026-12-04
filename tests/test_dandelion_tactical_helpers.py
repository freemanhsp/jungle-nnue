"""Post-hoc analysis honors real terminal limits and player viewpoint."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    'tactical_analysis', Path(__file__).resolve().parents[1] / 'scripts/analyze_dandelion_tactics.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class TacticalHelpersTests(unittest.TestCase):
    def test_draw_cutoff_removes_geometric_threat_and_bypasses_model(self):
        board = [0] * 63; board[8] = 7; board[52] = -1
        position = {'schema': 'jungle-position-v1', 'board': board, 'side': 1, 'ply': 199,
                    'no_capture': 199, 'rules': {'schema': 'jungle-scoring0-draw-none-v1',
                                              'max_plies': 400, 'max_no_capture': 200}}
        self.assertEqual(analysis.den_entries(position, -1), [[52, 59]])
        child = analysis.independent_play(position, [8, 9])
        self.assertEqual(analysis.den_entries(child, -1), [])
        self.assertEqual(analysis.targets(child, -1), {})
        def unusable_model(position):
            raise AssertionError('terminal must be adjudicated before model')
        self.assertEqual(analysis.utility(unusable_model, child, 1), 0.)

    def test_nonterminal_utility_swaps_player_viewpoint(self):
        board = [0] * 63; board[0] = -7; board[62] = 7
        position = {'schema': 'jungle-position-v1', 'board': board, 'side': -1, 'ply': 0,
                    'no_capture': 0, 'rules': {'schema': 'jungle-scoring0-draw-none-v1',
                                            'max_plies': 400, 'max_no_capture': 200}}
        self.assertEqual(analysis.utility(lambda p: .25, position, 1), -.25)
        self.assertEqual(analysis.utility(lambda p: .25, position, -1), .25)


if __name__ == '__main__':
    unittest.main()
