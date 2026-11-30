"""CNN orientation/forward, paired selection semantics and component arithmetic."""
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from test_supervision_data import row
from jungle_nnue.features import FEATURE_SCHEMA
from jungle_nnue.paired_training import (ValueCNN,CNN_SCHEMA,build_tensors,numpy_probabilities,read_probabilities)
from jungle_nnue.supervision_training import train_trial
from jungle_nnue.training import metrics
from jungle_nnue.paired_metrics import score


class PairedTrainingTests(unittest.TestCase):
    def test_cnn_fixed_masks_and_hand_calculated_corner_cross_correlation(self):
        torch.set_num_threads(1)
        r=row('a',0); r['board']=[0]*63; r['board'][0]=1; r['board'][62]=-8
        data=build_tensors([r],CNN_SCHEMA); x=data[0][0]
        self.assertEqual(tuple(x.shape),(1,22,9,7))
        self.assertEqual(float(x[0,0,0,0]),1)
        self.assertEqual(float(x[0,15,8,6]),1)
        self.assertEqual(float(x[0,17,8,3]),1)
        self.assertEqual(float(x[0,18,0,3]),1)
        self.assertEqual(float(x[0,21].sum()),12)
        m=ValueCNN({'input':'cnn','hidden':64,'schema':CNN_SCHEMA})
        self.assertEqual(sum(p.numel() for p in m.parameters()),71363)
        with torch.no_grad():
            for p in m.parameters(): p.zero_()
            m.conv1.weight[0,0,1,0]=.4  # rat at left neighbor contributes at output x=1
            m.conv2.weight[0,0,1,1]=1
            m.hidden.weight[0,1]=1
            m.output.weight[0,0]=1; m.output.weight[1,0]=-1
        expected=torch.tensor([[.4,-.4,0.]]).softmax(1).numpy()
        np.testing.assert_allclose(m(*data[0]).softmax(1).detach().numpy(),expected,atol=1e-7)
        np.testing.assert_allclose(numpy_probabilities(m,data[0]),expected,atol=1e-7)
        m.eval()
        self.assertEqual(m(*data[0]).dtype,torch.float64)
        self.assertEqual(m.conv1.weight.dtype,torch.float32)
        np.testing.assert_allclose(m(*data[0]).detach().softmax(1).numpy(),numpy_probabilities(m,data[0]),atol=1e-12)
        m.train()
        self.assertEqual(m(*data[0]).dtype,torch.float32)

    def test_soft_optimization_keeps_hard_selection_and_identical_initialization_batches(self):
        torch.set_num_threads(1)
        rows={'train':[row('a',0),row('b',1,target=(0,1,0))],
              'dev':[row('c',8),row('d',9,target=(0,0,1))]}
        for values in rows.values():
            for r in values: r['search_wld']=[.02,.03,.95]
        settings={'learning_rate':.003,'batch_size':2,'evaluation_batch_size':2,'checkpoints':[0,1,2,4]}
        results=[]
        with tempfile.TemporaryDirectory() as tmp:
            for target in ('hard','soft'):
                p=Path(tmp)/target
                result=train_trial(rows,{'input':'full','hidden':4,'schema':FEATURE_SCHEMA},19,settings,p,{},optimization_target=target)
                data=build_tensors(rows['dev'],FEATURE_SCHEMA)
                probabilities=torch.tensor(read_probabilities(p/'dev-selected.jsonl.gz'))
                independent=metrics(probabilities,data[1],data[2],[r['group_id'] for r in rows['dev']])
                self.assertEqual(independent,result['final_metrics']['dev'])
                best=min(result['history'],key=lambda e:e['metrics']['dev']['equal_group_cross_entropy'])
                self.assertEqual(result['selected_step'],best['step'])
                results.append(result)
        self.assertEqual(results[0]['initial_state_sha256'],results[1]['initial_state_sha256'])
        self.assertEqual(results[0]['minibatch_order_sha256'],results[1]['minibatch_order_sha256'])
        self.assertNotEqual(results[0]['history'][1]['metrics'],results[1]['history'][1]['metrics'])

    def test_saved_metric_group_weights_and_teacher_kl(self):
        rows=[row('a',0),row('a',1),row('b',2)]
        for r in rows: r['search_wld']=[.5,.25,.25]
        p=[[.5,.25,.25],[.5,.25,.25],[.25,.5,.25]]
        result,_=score(rows,p)
        self.assertAlmostEqual(result['group']['hard_ce'],(-math.log(.5)-math.log(.25))/2)
        self.assertAlmostEqual(result['row']['hard_ce'],(-2*math.log(.5)-math.log(.25))/3)
        self.assertAlmostEqual(result['group']['teacher_kl'],.125*math.log(2))
        with self.assertRaises(ValueError): score(rows,p[:2])

if __name__=='__main__': unittest.main()
