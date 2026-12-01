"""The shared opponent participates in four times as many games as each model."""
import unittest
from jungle_nnue.standard_evaluation import CONDITIONS
from jungle_nnue.standard_matches import estimates

class StandardMatchTests(unittest.TestCase):
    def test_cost_counts_all_thirty_two_opponent_games(self):
        rows=[]
        for depth in (2,4):
            for name in [*CONDITIONS,'handcrafted']:
                rows.append({'depth':depth,'evaluator':name,'search':{'seconds':.01 if name=='handcrafted' else .1,
                    'move':[0,1],'value':0.,'completed_depth':depth,'stop_reason':'max_depth'}})
        result=estimates(rows,{'safety_factor':2,'max_player_turns':200})
        self.assertAlmostEqual(result['4']['forecast_32_games_seconds'],1408.)
        self.assertTrue(result['4']['complete'])

if __name__=='__main__': unittest.main()
