"""Input-control semantics and short selected-state integration."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from jungle_nnue.features import FEATURE_SCHEMA
from jungle_nnue.supervision_training import StudyNetwork,numpy_probabilities,train_trial
from test_supervision_data import row


class StudyTrainingTests(unittest.TestCase):
    def test_input_controls_have_hand_calculated_outputs(self):
        inputs=(torch.tensor([[0,63]]),torch.tensor([[1.,1.]]),torch.zeros(1,17))
        inputs[2][0,0]=.5
        for mode in ('full','board','context','presence','linear_context'):
            model=StudyNetwork({'input':mode,'hidden':2,'schema':FEATURE_SCHEMA})
            with torch.no_grad():
                for p in model.parameters(): p.zero_()
                if mode=='linear_context':
                    model.linear.weight[0,0]=.3
                    model.linear.weight[1,0]=-.3
                    h=.15
                else:
                    model.core.pieces.weight[0,0]=.2
                    model.core.pieces.weight[1 if mode=='presence' else 63,0]=.4
                    model.core.context.weight[0,0]=.3
                    model.core.output.weight[0,0]=1
                    model.core.output.weight[1,0]=-1
                    h={'full':.75,'board':.6,'context':.15,'presence':.75}[mode]
            expected=torch.tensor([[h,-h,0.]]).softmax(1)
            actual=model(*inputs).softmax(1)
            self.assertTrue(torch.allclose(actual,expected,atol=1e-7),mode)
            np.testing.assert_allclose(numpy_probabilities(model,inputs),expected.detach().numpy(),atol=1e-7)

    def test_short_trial_preserves_selected_state_and_saved_curve(self):
        torch.set_num_threads(1)
        rows={'train':[row('a',0),row('a',1),row('b',7,target=(0,1,0))],
              'dev':[row('c',8),row('d',9,target=(0,0,1))]}
        settings={'learning_rate':.003,'batch_size':2,'evaluation_batch_size':2,'checkpoints':[0,1,2,4]}
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/'trial'
            result=train_trial(rows,{'input':'full','hidden':4,'schema':FEATURE_SCHEMA},19,settings,folder,{})
            self.assertEqual(result['restored_max_probability_error'],0)
            best=min(result['history'],key=lambda r:r['metrics']['dev']['equal_group_cross_entropy'])
            self.assertEqual(best['step'],result['selected_step'])
            with gzip.open(folder/'dev-curve.jsonl.gz','rt') as f: curve=[json.loads(line) for line in f]
            self.assertEqual([r['step'] for r in curve],[0,1,2,4])
            self.assertFalse((folder/'test-selected.jsonl.gz').exists())


if __name__=='__main__': unittest.main()
