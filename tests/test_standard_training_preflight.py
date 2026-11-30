"""No optimization: common initial functions and entropy-aware teacher metric."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from jungle_nnue.standard_training import initialize,score_teacher,score_decisions,export_core
from jungle_nnue.training import tensors,export_model
from jungle_nnue.inference import CPUModel
from jungle_nnue.features import FEATURE_SCHEMA,SHARED_FEATURE_SCHEMA
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.rules import initial_position


class TrainingPreflightTests(unittest.TestCase):
    def test_equal_width_features_share_initial_function_without_training(self):
        row={**observation(initial_position()),'target_wld':[.2,.3,.5],'weight':1}
        values=[]
        for name,schema in [('presence-h64',FEATURE_SCHEMA),('f1-h64',FEATURE_SCHEMA),('shared-h64',SHARED_FEATURE_SCHEMA)]:
            model=initialize(name,1729).eval()
            with torch.no_grad(): values.append(model(*tensors([row],schema)[0]).numpy())
        self.assertLess(float(np.max(np.abs(values[0]-values[1]))),1e-6)
        self.assertLess(float(np.max(np.abs(values[0]-values[2]))),1e-6)

    def test_perfect_soft_prediction_has_zero_kl_despite_positive_ce(self):
        rows=[{'group_id':'a','target_wld':[.25,.25,.5],'weight':1},
              {'group_id':'b','target_wld':[0,0,1],'weight':1}]
        score=score_teacher(rows,[r['target_wld'] for r in rows])
        self.assertEqual(score['teacher_kl'],0)
        self.assertEqual(score['utility_mse'],0)
        self.assertAlmostEqual(score['teacher_cross_entropy'],.5198603854199589)

    def test_child_perspective_and_prediction_ties_do_not_select_favorable_truth(self):
        rows=[{'id':'a'},{'id':'b'}]
        decisions=[{'children':['a','b'],'group_id':'g','all_children_nonterminal':True,
                    'parent_utilities':[-.2,.4],'gap':.6}]
        tied=score_decisions(rows,[[.5,.3,.2],[.5,.3,.2]],decisions)
        self.assertAlmostEqual(tied['teacher_utility_regret'],.3)
        self.assertEqual(tied['top_choice_accuracy'],.5)
        correct=score_decisions(rows,[[.8,.1,.1],[.1,.8,.1]],decisions)
        self.assertEqual(correct['teacher_utility_regret'],0)
        self.assertEqual(correct['top_choice_accuracy'],1)

    def test_presence_fold_and_nonzero_shared_export_match_independent_cpu(self):
        from jungle_nnue.engine.rules import Position
        board=[0]*63; board[8]=1; board[9]=-8; board[62]=-2
        row={**observation(Position(tuple(board))),'target_wld':[.2,.3,.5],'weight':1}
        with tempfile.TemporaryDirectory() as tmp:
            for name,schema in [('presence-h64',FEATURE_SCHEMA),('shared-h64',SHARED_FEATURE_SCHEMA)]:
                model=initialize(name,1729).eval()
                if name=='shared-h64':
                    with torch.no_grad(): model.core.pieces.weight[1008:]=.1
                with torch.no_grad(): expected=model(*tensors([row],schema)[0]).softmax(1).numpy()[0]
                path=Path(tmp)/(name+'.json'); export_model(path,export_core(model),{})
                self.assertLess(float(np.abs(expected-CPUModel.load(path).predict(row)).max()),1e-6)

if __name__=='__main__': unittest.main()
