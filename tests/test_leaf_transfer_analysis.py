import json
import unittest
import numpy as np
from jungle_nnue.leaf_transfer_analysis import tactical_errors


class ProvedOutcomeDirection(unittest.TestCase):
    def test_white_turn_loss_and_unproved_terminal_are_distinct(self):
        rows=[{'position':{'side':-1},'arm':'L','group_id':'a'},
              {'position':{'side':1},'arm':'O','group_id':'b'},
              {'position':{'side':1},'arm':'L','group_id':'c'}]
        proofs=[{'winner':1},{'winner':1},{'winner':None}]
        result=tactical_errors(rows,np.asarray([[.91,.08,.01],[.8,.1,.1],[.99,.005,.005]]),proofs)
        self.assertEqual(result['all']['proved_nonterminal_rows'],2)
        self.assertEqual(result['L']['wrong_or_tied_utility'],1)
        self.assertEqual(result['L']['wrong_opposite_probability_at_least_0_9'],1)
        self.assertEqual(result['O']['wrong_or_tied_utility'],0)
        self.assertAlmostEqual(result['all']['mean_probability_on_proved_class'],.44)
        self.assertIs(type(result['L']['wrong_opposite_probability_at_least_0_9']), int)
        self.assertEqual(json.loads(json.dumps(result)), result)
