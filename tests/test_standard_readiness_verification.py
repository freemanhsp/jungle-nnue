"""A saved legal trajectory must still follow the declared seed and side policies."""
import copy
import random
import unittest
from jungle_nnue.data.standard_readiness_verification import check_random_recipe
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import initial_position,legal_moves


class ReadinessRecipeTests(unittest.TestCase):
    def test_seed_and_policy_tampering_is_rejected(self):
        rng=random.Random(1); g=Game(initial_position())
        for _ in range(17): g.push(rng.choice(legal_moves(g.position)))
        episode={'seed':1,'profile':['random','random'],'log':g.to_dict(),'anchor_slots':[17],
                 'turns':[{'policy':'random','action':'random','search':None} for _ in range(17)]}
        recipe={'public_prefix_plies':16,'epsilon':.2,'anchors_per_game':8,'search_nodes':100000}
        self.assertEqual(check_random_recipe(episode,recipe),[])
        bad=copy.deepcopy(episode); bad['seed']=2
        with self.assertRaises(ValueError): check_random_recipe(bad,recipe)
        bad=copy.deepcopy(episode); bad['turns'][0]['policy']='hand'
        with self.assertRaises(ValueError): check_random_recipe(bad,recipe)

if __name__=='__main__': unittest.main()
