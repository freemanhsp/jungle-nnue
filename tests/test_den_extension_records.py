"""Saved evidence must respect variable PV length, allocation and score parity."""
import copy
import unittest

from jungle_nnue.engine.den_extension_experiment import audit_search, line_audit
from jungle_nnue.engine.evaluation import handcrafted
from jungle_nnue.engine.optimized_search import search
from jungle_nnue.engine.rules import initial_position
from jungle_nnue.engine.verification import independent_moves, independent_play
from test_engine_rules import position


class DenRecordTests(unittest.TestCase):
    def test_recomputes_long_pv_and_rejects_score_or_allowance_changes(self):
        p = position({0: 1, 53: -1})
        limits = {'max_depth':1, 'max_nodes':100000, 'time_limit':2., 'den_extension_plies':2}
        s = search(p, handcrafted, **limits).to_dict()
        self.assertGreater(len(s['pv']), s['completed_depth'])
        self.assertLessEqual(audit_search(p.to_dict(), s, {'limits':limits}, handcrafted), 1e-12)
        bad = copy.deepcopy(s); bad['value'] += .1; bad['iterations'][-1]['value'] += .1
        with self.assertRaises(ValueError): audit_search(p.to_dict(), bad, {'limits':limits}, handcrafted)
        bad = {**s, 'den_extension_plies':0}
        with self.assertRaises(ValueError): line_audit(p.to_dict(), bad, handcrafted)

    def test_quiet_pv_cannot_be_artificially_extended(self):
        p = initial_position(); s = search(p, handcrafted, max_depth=1, den_extension_plies=2).to_dict()
        self.assertEqual(len(s['pv']), 1)
        self.assertLessEqual(line_audit(p.to_dict(), s, handcrafted), 1e-12)
        child = independent_play(p.to_dict(), s['move'])
        bad = {**s, 'pv':[s['move'], list(independent_moves(child)[0])], 'pv_plies':2}
        with self.assertRaises(ValueError): line_audit(p.to_dict(), bad, handcrafted)

    def test_terminal_pv_uses_real_distance_before_nominal_depth(self):
        p = position({2: 1, 52: -1})
        s = search(p, handcrafted, max_depth=4, den_extension_plies=2).to_dict()
        self.assertEqual(s['stop_reason'], 'proven_win')
        self.assertEqual(len(s['pv']), 1)
        self.assertEqual(line_audit(p.to_dict(), s, handcrafted), 0.)

    def test_zero_iteration_is_diagnostic_only_and_cannot_publish_a_score(self):
        p = initial_position()
        limits = {'max_depth':1, 'max_nodes':1, 'time_limit':2., 'den_extension_plies':2}
        s = search(p, handcrafted, **limits).to_dict()
        self.assertEqual(s['completed_depth'], 0)
        with self.assertRaises(ValueError): audit_search(p.to_dict(), s, {'limits':limits}, handcrafted)
        self.assertIsNone(audit_search(p.to_dict(), s, {'limits':limits}, handcrafted, allow_uncompleted=True))
        with self.assertRaises(ValueError):
            audit_search(p.to_dict(), {**s, 'value':0.}, {'limits':limits}, handcrafted, allow_uncompleted=True)
