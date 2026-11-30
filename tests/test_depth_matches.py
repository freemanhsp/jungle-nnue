"""Distinct risks: strict acceptance, proved exception, crossed colors and independent audit."""
import copy
import math
import time
import unittest

from jungle_nnue.engine.depth_match import (CONDITIONS, MatchBudget, assignments, deep_accepted,
    play_depth_match, soft_score, summarize_games, threat_cases)
from jungle_nnue.engine.depth_match_verification import audit_turn, independent_summaries
from jungle_nnue.engine.decision_verification import TerminalProof
from jungle_nnue.engine.evaluation import handcrafted
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.search import search
from jungle_nnue.engine.verification import replay
from test_decision_diagnostic import position

SETTINGS = {'shallow': {'max_depth': 3, 'max_nodes': 192},
            'deep': {'max_depth': 4, 'max_nodes': 1000, 'time_limit': 10.}}
MODELS = {'handcrafted': handcrafted, 'f1-h64-soft': handcrafted}


class DepthMatchTests(unittest.TestCase):
    def test_truncated_deep_search_is_preserved_but_never_played(self):
        opening = Game(position({17: 2, 62: -8})).to_dict()
        settings = copy.deepcopy(SETTINGS)
        settings['deep']['max_nodes'] = 6
        budget = MatchBudget(100, time.perf_counter() + 10)
        r = play_depth_match(opening, 'deep-shallow', 1, MODELS, settings, budget)
        self.assertFalse(r['complete'])
        self.assertEqual(r['stop_reason'], 'deep_search_incomplete')
        self.assertEqual(r['turns'], [])
        self.assertEqual(r['log'], opening)
        self.assertEqual(budget.used, 6)
        self.assertEqual(r['rejected_search']['search']['completed_depth'], 1)
        self.assertEqual(replay(r['log'])[-1], opening['final'])

    def test_actual_three_ply_win_is_the_only_early_deep_exception(self):
        p = position({17: 2, 62: -8})
        s = search(p, handcrafted, max_depth=4, max_nodes=1000)
        self.assertEqual(s.completed_depth, 3)
        self.assertEqual(s.stop_reason, 'proven_win')
        self.assertTrue(deep_accepted(s))
        for edits in ({'value': .8}, {'stop_reason': 'node_budget'}, {'completed_depth': 0}, {'value': 10000.}):
            self.assertFalse(deep_accepted({**s.to_dict(), **edits}))
        r = play_depth_match(Game(p).to_dict(), 'deep-deep', 1, MODELS, SETTINGS,
                             MatchBudget(10000, time.perf_counter() + 10))
        self.assertTrue(r['complete'])
        self.assertEqual(r['log']['result'], {'winner': 1, 'reason': 'den'})
        self.assertTrue(all(deep_accepted(t['search']) for t in r['turns']))
        self.assertEqual(replay(r['log'])[-1], r['log']['final'])

    def test_factorial_tiers_colors_and_reused_scores_keep_paired_meaning(self):
        games = []
        for index, (condition, f, h) in enumerate(CONDITIONS):
            for opening in range(4):
                for swap in (0, 1):
                    black, white, tiers = assignments(condition, swap)
                    self.assertEqual(tiers, {'f1-h64-soft': f, 'handcrafted': h})
                    self.assertEqual(black, 'f1-h64-soft' if swap else 'handcrafted')
                    # All shallow F1 games lose; F1-only deepening wins; remaining draws.
                    winner = (-1 if swap else 1) if index == 0 else ((1 if swap else -1) if index == 1 else 0)
                    g = {'condition': condition, 'opening_index': opening, 'swap': swap,
                         'black': black, 'white': white, 'complete': True, 'result': {'winner': winner, 'reason': 'den'},
                         'reused': index == 0, 'plies_played': 1, 'nodes': 10, 'seconds': .1, 'board_side_repeats': 0}
                    self.assertEqual(soft_score(g), [0., 1., .5, .5][index])
                    games.append(g)
        report = summarize_games(games)
        self.assertEqual(report, independent_summaries(games))
        self.assertEqual(report['paired_changes']['deepen_f1_hand_shallow']['total_score_change'], 8.)
        self.assertEqual(report['paired_changes']['deepen_hand_f1_deep']['total_score_change'], -4.)
        incomplete = copy.deepcopy(games)
        incomplete[-1]['complete'] = False
        self.assertIsNone(soft_score(incomplete[-1]))
        self.assertEqual(summarize_games(incomplete)['paired_changes']['deepen_f1_hand_deep']['complete_pairs'], 7)

    def test_independent_audit_rejects_fake_depth_and_false_win(self):
        p = position({17: 2, 62: -8})
        s = search(p, handcrafted, max_depth=4, max_nodes=1000).to_dict()
        turn = {'ply_before': p.ply, 'side': p.side, 'evaluator': 'f1-h64-soft', 'search': s}
        proof = TerminalProof(math.inf)
        result = audit_turn(p.to_dict(), turn, 'f1-h64-soft', 'deep', SETTINGS['deep'], handcrafted, proof, s['move'])
        self.assertEqual(result['terminal_proofs'], 1)
        shallow = copy.deepcopy(turn)
        shallow['search'] = search(p, handcrafted, max_depth=1, max_nodes=100).to_dict()
        with self.assertRaisesRegex(ValueError, 'completed depth'):
            audit_turn(p.to_dict(), shallow, 'f1-h64-soft', 'deep', SETTINGS['deep'], handcrafted, proof)
        forged = copy.deepcopy(turn)
        forged['search']['pv'] = forged['search']['pv'][:1]
        with self.assertRaisesRegex(ValueError, 'reported depth'):
            audit_turn(p.to_dict(), forged, 'f1-h64-soft', 'deep', SETTINGS['deep'], handcrafted, proof)
        wrong_label = copy.deepcopy(turn)
        wrong_label['evaluator'] = 'handcrafted'
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            audit_turn(p.to_dict(), wrong_label, 'f1-h64-soft', 'deep', SETTINGS['deep'], handcrafted, proof)


if __name__ == '__main__': unittest.main()
