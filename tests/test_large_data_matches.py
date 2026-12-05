"""Identity hazards when identical selected models reuse a completed match."""
import copy
import time
import unittest

from jungle_nnue.large_data_matches import comparison_key, PortableEvaluator
from jungle_nnue.capacity_restart_matches import WideF1Evaluator
from jungle_nnue.engine.depth_match_verification import audit_turn
from jungle_nnue.engine.decision_verification import TerminalProof
from jungle_nnue.engine.rules import Position
from jungle_nnue.engine.search import search
from jungle_nnue.inference import CPUModel
from test_capacity_restart_matches import document, BINDING


class MatchReuseTests(unittest.TestCase):
    def test_independent_probability_model_audits_real_search_pv(self):
        data = document(64)
        fast = WideF1Evaluator(data, {'kind': 'f1', 'hidden': 64}, BINDING)
        portable = PortableEvaluator(CPUModel(data))
        board = [0] * 63
        board[17], board[45] = 2, -3
        p = Position(tuple(board), side=1, ply=49, no_capture=13)
        settings = {'max_depth': 2, 'max_nodes': 250000, 'time_limit': 10}
        result = search(p, fast, **settings)
        turn = {'ply_before': p.ply, 'side': p.side, 'evaluator': 'student',
                'search': result.to_dict()}
        audited = audit_turn(p.to_dict(), turn, 'student', 'common', settings,
                             portable, TerminalProof(time.perf_counter() + 5))
        self.assertEqual(audited['pv_moves'], 2)
        self.assertLess(audited['score_error'], 1e-12)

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
