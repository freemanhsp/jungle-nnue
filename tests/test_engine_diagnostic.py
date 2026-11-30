"""Small match/replay integration and independent checker boundaries."""
import copy
import time
import unittest

from jungle_nnue.engine.diagnostic import play_match
from jungle_nnue.engine.evaluation import handcrafted
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import Move, legal_moves
from jungle_nnue.engine.verification import independent_moves, independent_play, replay
from test_engine_rules import position


class DiagnosticTests(unittest.TestCase):
    def test_complete_match_and_budget_interruption_preserve_replayable_log(self):
        opening=Game(position({17:2,62:-8}))
        match=play_match(opening,'hand','zero',{'hand':handcrafted,'zero':lambda _:0.},
                         {'max_depth':3,'max_nodes':1000},time.perf_counter()+10)
        self.assertTrue(match['complete'])
        self.assertEqual(match['log']['result'],{'winner':1,'reason':'den'})
        self.assertEqual(replay(match['log'])[-1],match['log']['final'])
        bad=copy.deepcopy(match['log'])
        bad['final']['no_capture']+=1
        with self.assertRaises(ValueError): replay(bad)
        interrupted=play_match(opening,'hand','zero',{}, {'max_depth':3,'max_nodes':1000},0.)
        self.assertFalse(interrupted['complete'])
        self.assertEqual(len(interrupted['turns']),0)
        self.assertIsNone(interrupted['log']['result'])

    def test_independent_all_target_method_water_jump_and_capture_transition(self):
        p=position({21:6,24:-2,22:1})
        self.assertNotIn((21,24),independent_moves(p.to_dict()))
        p=position({21:6,24:-2})
        self.assertIn((21,24),independent_moves(p.to_dict()))
        p=position({51:8,52:-1},ply=20,no_capture=7)
        child=independent_play(p.to_dict(),[51,52])
        self.assertEqual(child['ply'],21)
        self.assertEqual(child['no_capture'],0)
        self.assertEqual(child['board'][52],8)
        self.assertEqual(child['side'],-1)
        p=position({22:1,15:-1})
        self.assertNotIn((22,15),independent_moves(p.to_dict()))


if __name__=='__main__': unittest.main()
