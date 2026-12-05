"""Independent full-width oracle for a bounded, variable-horizon den search."""
import itertools
import unittest

from jungle_nnue.engine.evaluation import handcrafted
from jungle_nnue.engine.optimized_search import ALGORITHM, DEN_ALGORITHM, search
from jungle_nnue.engine.rules import Move, Position, initial_position
from jungle_nnue.engine.search import MATE
from jungle_nnue.engine.verification import independent_moves, independent_outcome, independent_play
from test_engine_rules import position


def near_den(p):
    # Independent constants and loop; do not use the production trigger or DENS.
    for square, animal in enumerate(p['board']):
        if animal:
            target = 3 if animal > 0 else 59
            if abs(square % 7 - target % 7) + abs(square // 7 - target // 7) <= 2:
                return True
    return False


def oracle(p, depth, extra, evaluator, distance=0):
    end = independent_outcome(p)
    if end:
        return (0. if not end['winner'] else (MATE-distance)*end['winner']*p['side']), set()
    if not depth and (not extra or not near_den(p)):
        return evaluator(Position.from_dict(p)), set()
    values = {m: -oracle(independent_play(p, m), max(0, depth-1),
                         extra if depth else extra-1, evaluator, distance+1)[0]
              for m in independent_moves(p)}
    value = max(values.values())
    return value, {m for m, v in values.items() if abs(v-value) < 1e-12}


class DenExtensionTests(unittest.TestCase):
    def test_variable_horizon_matches_independent_full_enumeration_and_pv(self):
        roots = [position({0: 1, 52: -1}), position({51: 2, 52: -1, 6: -7}),
                 position({2: 1, 52: -1}), position({21: 6, 24: -2, 22: -1}),
                 position({15: -7, 43: 2}, side=-1),
                 position({17: 2, 62: -8}, ply=399, no_capture=199)]
        for p in roots:
            for depth, extra in ((1, 1), (1, 2), (2, 2)):
                value, best = oracle(p.to_dict(), depth, extra, handcrafted)
                for cap in (0, 3, 2000):
                    s = search(p, handcrafted, max_depth=depth, den_extension_plies=extra,
                               tt_capacity=cap, max_nodes=100000, stop_on_forced_loss=False)
                    self.assertAlmostEqual(s.value, value, places=12)
                    self.assertIn(tuple(s.move.to_list()), best)
                    self.assertLessEqual(s.max_reached_depth, depth+extra)
                    for row in s.iterations:
                        leaf = p.to_dict()
                        for index, m in enumerate(row['pv']):
                            if index >= row['depth']:
                                self.assertTrue(near_den(leaf))
                            leaf = independent_play(leaf, m)
                        n = len(row['pv']); end = independent_outcome(leaf)
                        if end:
                            expected = 0. if not end['winner'] else (MATE-n)*end['winner']*leaf['side']
                        else:
                            self.assertTrue(row['depth'] <= n <= row['depth']+extra)
                            self.assertTrue(n == row['depth']+extra or not near_den(leaf))
                            expected = handcrafted(Position.from_dict(leaf))
                        self.assertAlmostEqual(row['value'], (-1)**n*expected, places=12)

    def test_rule_proof_overrides_optimistic_leaf_and_keeps_counter_den_win(self):
        lost = search(position({0: 1, 52: -1}), lambda _: .99,
                      max_depth=1, den_extension_plies=2)
        self.assertEqual(lost.stop_reason, 'proven_loss')
        self.assertEqual(lost.value, -MATE+2)
        self.assertEqual(lost.completed_depth, 1)
        defense = search(position({51: 2, 52: -1, 6: -7}), lambda _: 0.,
                         max_depth=1, den_extension_plies=2)
        self.assertEqual(defense.move, Move(51, 52))
        winning = search(position({2: 1, 52: -1}), lambda _: .99,
                         max_depth=1, den_extension_plies=2)
        self.assertEqual(winning.move, Move(2, 3))
        self.assertEqual(winning.value, MATE-1)

    def test_extension_consumes_path_budget_and_shares_interrupt_limits(self):
        p = position({0: 1, 53: -1})
        full = search(p, handcrafted, max_depth=1, den_extension_plies=2)
        self.assertGreater(full.extension_triggers, 0)
        self.assertGreater(full.extension_nodes, 0)
        self.assertGreater(full.extension_limit_leaves, 0)
        self.assertLessEqual(full.max_reached_depth, 3)
        partial = search(p, handcrafted, max_depth=8, den_extension_plies=2, max_nodes=full.nodes+1)
        self.assertEqual(partial.stop_reason, 'node_budget')
        self.assertEqual(partial.completed_depth, 1)
        self.assertEqual(partial.value, full.value)
        self.assertEqual(partial.pv, full.pv)
        self.assertLessEqual(partial.nodes, full.nodes+1)
        cancelled = search(p, handcrafted, den_extension_plies=2, cancel=lambda: True)
        self.assertEqual(cancelled.nodes, 0)
        timed = search(p, handcrafted, den_extension_plies=2,
                       time_limit=.5, clock=itertools.count().__next__)
        self.assertEqual(timed.completed_depth, 0)
        ended = position({3: 1, 62: -1}, side=-1)
        def forbidden(_):
            raise AssertionError('terminal passed to evaluator')
        self.assertEqual(search(ended, forbidden, den_extension_plies=2).extension_triggers, 0)

    def test_default_off_preserves_baseline_identity_and_quiet_leaf(self):
        p = initial_position()
        a = search(p, handcrafted, max_depth=2)
        b = search(p, handcrafted, max_depth=2, den_extension_plies=0)
        for key in ('move', 'value', 'nodes', 'evaluations', 'pv'):
            self.assertEqual(getattr(a, key), getattr(b, key))
        quiet = search(p, handcrafted, max_depth=1, den_extension_plies=2)
        self.assertEqual(quiet.value, search(p, handcrafted, max_depth=1).value)
        self.assertEqual(quiet.extension_nodes, 0)
        self.assertEqual(a.to_dict()['algorithm'], ALGORITHM)
        self.assertEqual(quiet.to_dict()['algorithm'], DEN_ALGORITHM)
        for invalid in (True, -1, 5, 1.5):
            with self.assertRaises(ValueError):
                search(p, handcrafted, den_extension_plies=invalid)
