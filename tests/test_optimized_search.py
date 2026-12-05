"""Independent minimax, full-state cache identity and interruption boundaries."""
import itertools
import unittest

from jungle_nnue.engine.evaluation import handcrafted
from jungle_nnue.engine.optimized_search import search
from jungle_nnue.engine.rules import Move, Rules, initial_position
from jungle_nnue.engine.search import MATE
from jungle_nnue.engine.verification import exhaustive, independent_outcome, independent_play
from test_engine_rules import position


class OptimizedSearchTests(unittest.TestCase):
    def test_exact_search_matches_independent_minimax_and_legal_leaf_values(self):
        roots = [position({0: 1, 62: -1}), position({51: 2, 52: -1, 6: -7}),
                 position({15: -7, 43: 2}, side=-1),
                 position({17: 2, 62: -8}, ply=198, no_capture=198)]
        for p in roots:
            for depth in (1, 2, 3, 4):
                value, best = exhaustive(p.to_dict(), depth, handcrafted)
                for cap, ordering in ((0, False), (1, True), (2000, True)):
                    actual = search(p, handcrafted, max_depth=depth, max_nodes=100_000,
                                    tt_capacity=cap, use_ordering=ordering, stop_on_forced_loss=False)
                    self.assertTrue(actual.completed_depth == depth or actual.stop_reason == 'proven_win')
                    self.assertAlmostEqual(actual.value, value, places=12)
                    self.assertIn(tuple(actual.move.to_list()), best)
                    self.assertLessEqual(actual.tt_entries, cap)
                    for iteration in actual.iterations:
                        leaf = p.to_dict()
                        for move in iteration['pv']:
                            leaf = independent_play(leaf, move)
                        end = independent_outcome(leaf); n = len(iteration['pv'])
                        expected = (0. if end['winner'] == 0 else (MATE-n)*end['winner']*leaf['side']) if end else handcrafted(type(p).from_dict(leaf))
                        self.assertAlmostEqual(iteration['value'], (-1)**n*expected, places=12)

    def test_transpositions_reduce_evaluations_without_changing_value(self):
        p = position({0: 1, 62: -1})
        plain = search(p, handcrafted, max_depth=5, max_nodes=100_000, tt_capacity=0, use_ordering=False)
        cached = search(p, handcrafted, max_depth=5, max_nodes=100_000, tt_capacity=5000, use_ordering=False)
        self.assertEqual(cached.completed_depth, 5)
        self.assertAlmostEqual(plain.value, cached.value, places=12)
        self.assertGreater(cached.tt_cutoffs, 0)
        self.assertLess(cached.evaluations, plain.evaluations)

    def test_tables_do_not_leak_between_counters_rules_or_evaluators(self):
        early = position({0: 1, 62: -1})
        near = position({0: 1, 62: -1}, ply=399, no_capture=199)
        first = search(early, lambda _: .7, max_depth=1)
        draw = search(near, lambda _: .7, max_depth=1)
        other = search(early, lambda _: -.3, max_depth=1)
        self.assertEqual(first.value, -.7)
        self.assertEqual(draw.value, 0.)
        self.assertEqual(other.value, .3)
        changed = position({0: 1, 62: -1}, ply=10, no_capture=10, rules=Rules(max_no_capture=11))
        self.assertEqual(search(changed, lambda _: .7, max_depth=1).value, 0.)

    def test_interruption_publishes_only_completed_iteration(self):
        p = initial_position()
        one = search(p, handcrafted, max_depth=1, max_nodes=1000)
        stopped = search(p, handcrafted, max_depth=8, max_nodes=one.nodes+1)
        self.assertEqual(stopped.stop_reason, 'node_budget')
        self.assertEqual(stopped.completed_depth, 1)
        self.assertEqual(stopped.value, one.value)
        self.assertEqual(stopped.move, one.move)
        self.assertEqual([r['depth'] for r in stopped.iterations], [1])
        self.assertLessEqual(stopped.nodes, one.nodes+1)
        timed = search(p, handcrafted, time_limit=.5, clock=itertools.count().__next__)
        self.assertEqual(timed.stop_reason, 'time_budget')
        self.assertEqual(timed.completed_depth, 0)
        self.assertIsNone(timed.value)
        cancelled = search(p, handcrafted, cancel=lambda: True)
        self.assertEqual(cancelled.stop_reason, 'cancelled')
        self.assertEqual(cancelled.nodes, 0)

    def test_terminal_and_proven_loss_are_distinct_from_negative_network_value(self):
        p = position({51: 2, 52: -1, 6: -7})
        defending = search(p, lambda _: 0., max_depth=4, max_nodes=10000)
        self.assertEqual(defending.move, Move(51, 52))
        p = position({0: 1, 52: -1})
        lost = search(p, lambda _: 0., max_depth=8, max_nodes=10000)
        self.assertEqual(lost.stop_reason, 'proven_loss')
        self.assertEqual(lost.value, -MATE+2)
        normal = search(initial_position(), lambda _: -1., max_depth=2, max_nodes=10000)
        self.assertEqual(normal.stop_reason, 'max_depth')
        ended = position({3: 1, 62: -1}, side=-1)
        def forbidden(_):
            raise AssertionError('terminal passed to evaluator')
        self.assertEqual(search(ended, forbidden).stop_reason, 'terminal')

    def test_rejects_invalid_limits_and_leaf_scores(self):
        for args in ({'max_depth': True}, {'tt_capacity': -1}, {'max_nodes': 0},
                     {'time_limit': float('nan')}, {'use_ordering': 1}):
            with self.assertRaises(ValueError):
                search(initial_position(), handcrafted, **args)
        for value in (float('inf'), -2.):
            with self.assertRaises(ValueError):
                search(initial_position(), lambda _: value, max_depth=1)
