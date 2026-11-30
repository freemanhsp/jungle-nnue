"""Search signs, exact minimax, interruption and frozen evaluator interface risks."""

import itertools
import math
import unittest

from jungle_nnue.engine.context import observation
from jungle_nnue.engine.evaluation import EVALUATOR_SCHEMA, FrozenEvaluator, handcrafted
from jungle_nnue.engine.rules import Move, Position, Rules, adjudicate, initial_position, legal_moves, play
from jungle_nnue.engine.search import MATE, search
from test_engine_rules import position


def exhaustive(p, depth, evaluator, distance=0):
    terminal=adjudicate(p)
    if terminal is not None:
        return (0. if not terminal.winner else (MATE-distance)*terminal.winner*p.side), set()
    if not depth:
        return evaluator(p), set()
    values={m:-exhaustive(play(p,m),depth-1,evaluator,distance+1)[0] for m in legal_moves(p)}
    best=max(values.values())
    return best,{m for m,v in values.items() if v==best}


class SearchTests(unittest.TestCase):
    def test_alpha_beta_matches_independent_exhaustive_minimax(self):
        roots=[position({17:2,62:-8}),position({51:2,52:-1,6:-7}),position({0:1,62:-1}),
               position({15:-7,43:2},side=-1)]
        for p in roots:
            for depth in (1,2,3):
                value,moves=exhaustive(p,depth,handcrafted)
                actual=search(p,handcrafted,max_depth=depth,max_nodes=100_000)
                self.assertAlmostEqual(actual.value,value,places=12)
                self.assertIn(actual.move,moves)

    def test_terminal_before_network_and_forced_defense_needs_two_layers(self):
        p=position({10:1,6:-7})
        result=search(p,lambda _:0.,max_depth=3,max_nodes=10000)
        self.assertEqual(result.move,Move(10,3))
        self.assertEqual(result.value,MATE-1)
        end=play(p,result.move)
        def forbidden(_):
            raise AssertionError('terminal was passed to network')
        self.assertIsNone(search(end,forbidden).move)
        p=position({51:2,52:-1,6:-7})
        self.assertEqual(search(p,lambda _:0.,max_depth=2,max_nodes=10000).move,Move(51,52))
        p=position({17:2,62:-8})
        self.assertEqual(search(p,lambda _:0.,max_depth=3,max_nodes=10000).move,Move(17,10))

    def test_budget_discards_incomplete_iteration_and_returns_legal_fallback(self):
        p=initial_position()
        complete=search(p,handcrafted,max_depth=1,max_nodes=1000)
        truncated=search(p,handcrafted,max_depth=3,max_nodes=complete.nodes+1)
        self.assertEqual(truncated.completed_depth,1)
        self.assertEqual(truncated.move,complete.move)
        self.assertEqual(truncated.value,complete.value)
        self.assertLessEqual(truncated.nodes,complete.nodes+1)
        fallback=search(p,handcrafted,max_nodes=1)
        self.assertEqual(fallback.completed_depth,0)
        self.assertIsNone(fallback.value)
        self.assertIn(fallback.move,legal_moves(p))
        timed=search(p,handcrafted,time_limit=.5,clock=itertools.count().__next__)
        self.assertEqual(timed.stop_reason,'time_budget')
        self.assertEqual(timed.nodes,0)

    def test_nonfinite_or_wrong_scale_evaluator_is_rejected(self):
        for value in (float('nan'),2.):
            with self.assertRaises(ValueError):
                search(initial_position(),lambda _:value,max_depth=1,max_nodes=100)

    def test_frozen_wld_utility_and_current_player_mapping(self):
        pieces=[[0.,0.] for _ in range(1008)]
        pieces[10]=[1.,0.]
        document={'schema':EVALUATOR_SCHEMA,'condition':'f1-h64-soft','seed':1729,
                  'model':{'schema':'jungle-f1-float-json-v1','feature_schema':'jungle-f1-piece-square-context-v1',
                           'rules':{'scoring':0,'draw':'draw','loop':'none'},'classes':['win','loss','draw'],
                           'activation':'clip_0_1','source_dtype':'float32','hidden':2,
                           'weights':{'pieces':pieces,'context':[[0.]*17 for _ in range(2)],
                                      'hidden_bias':[0.,0.],'output':[[2.,0.],[0.,0.],[0.,0.]],
                                      'output_bias':[0.,0.,0.]}}}
        evaluator=FrozenEvaluator(document)
        p=position({10:1,62:-2})
        expected=(math.exp(2)-1)/(math.exp(2)+2)
        self.assertAlmostEqual(evaluator(p),expected)
        white=position({52:-1,6:2},side=-1)
        self.assertEqual(observation(p)['board'],observation(white)['board'])
        self.assertEqual(evaluator(p),evaluator(white))
        self.assertAlmostEqual(handcrafted(p),handcrafted(white))


if __name__=='__main__':
    unittest.main()
