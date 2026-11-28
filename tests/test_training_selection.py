"""Equal-component scoring and preservation of an earlier selected checkpoint."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from jungle_nnue.data.research import write_split
from jungle_nnue.model import load_checkpoint
from jungle_nnue.screening import training_view
from jungle_nnue import training
from test_capture_features import position

ROOT = Path(__file__).resolve().parents[1]

class SelectionTests(unittest.TestCase):
    def test_equal_group_loss_matches_full_group_objective_with_mean_one_weights(self):
        weights = training.equal_group_weights(torch.ones(3), ['a','a','b'])
        self.assertTrue(torch.allclose(weights,torch.tensor([.75,.75,1.5])))
        logits = torch.log(torch.tensor([[.8,.1,.1],[.8,.1,.1],[.1,.2,.7]]))
        target = torch.tensor([[1.,0,0],[1.,0,0],[0,1.,0]])
        expected = (-math.log(.8)-math.log(.2))/2
        self.assertAlmostEqual(float(training.weighted_loss(logits,target,weights,batch_mean=True)),expected,places=6)

    def test_group_equal_metric_does_not_weight_longer_games_more(self):
        p = torch.tensor([[.8,.1,.1],[.8,.1,.1],[.1,.2,.7]], dtype=torch.float64)
        t = torch.tensor([[1.,0,0],[1.,0,0],[0,1.,0]])
        result = training.metrics(p,t,torch.ones(3),['a','a','b'])
        self.assertAlmostEqual(result['cross_entropy'],(-2*math.log(.8)-math.log(.2))/3)
        self.assertAlmostEqual(result['equal_group_cross_entropy'],(-math.log(.8)-math.log(.2))/2)
        self.assertEqual(result['groups'],2)

    def test_training_saves_earlier_weights_and_optimizer_instead_of_live_last_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / 'data'
            dataset.mkdir()
            rows = []
            for i in range(3):
                row = position([(i,1,1)])
                row.update(target_wld=[1,0,0] if i<2 else [0,1,0], weight=1,
                           group_id='train'+str(i) if i<2 else 'dev',
                           source={'sha256':'fixture','row_zero_based':i,'training_step':1,'game_hash':str(i)})
                rows.append(row)
            stats = {'train':write_split(dataset/'train.jsonl',rows[:2]),'dev':write_split(dataset/'dev.jsonl',rows[2:])}
            manifest={'dataset_id':'fixture','dataset_schema':'jungle-observation-wld-v1',
                      'config':{'profile':rows[0]['rules']},'split_overlap':{'games':0},'splits':stats}
            training.write_json(dataset/'manifest.json',manifest)
            config={'schema_version':1,'run_id':'fixture','seed':1,'hidden':2,'epochs':3,
                    'batch_size':2,'learning_rate':.003,'threads':1,'cpu_probability_tolerance':1e-5,
                    'selection_metric':'equal_group_cross_entropy'}
            training.write_json(root/'config.json',config)
            original=training.evaluate
            calls=0
            def controlled_curve(model,data,group_ids=None):
                nonlocal calls
                result,probabilities=original(model,data,group_ids)
                if group_ids==['dev']:
                    calls+=1
                    if calls<=4:
                        result['equal_group_cross_entropy']=[.8,.2,.5,.7][calls-1]
                return result,probabilities
            with patch.object(training,'evaluate',side_effect=controlled_curve):
                result=training.run_training(dataset,root/'config.json',root/'selected',ROOT)
            self.assertEqual(result['selection']['selected_epoch'],1)
            selected,state=load_checkpoint(root/'selected/checkpoint.pt')
            self.assertEqual(state['epoch'],1)
            self.assertEqual(float(next(iter(state['optimizer']['state'].values()))['step']),1)
            config.pop('selection_metric')
            config['epochs']=1
            training.write_json(root/'reference.json',config)
            training.run_training(dataset,root/'reference.json',root/'reference',ROOT)
            expected,_=load_checkpoint(root/'reference/checkpoint.pt')
            for name,value in expected.state_dict().items():
                self.assertTrue(torch.equal(value,selected.state_dict()[name]),name)

    def test_training_view_does_not_open_reserved_test(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset=Path(directory)
            (dataset/'train.jsonl').write_text('{}\n')
            (dataset/'dev.jsonl').write_text('{}\n')
            stats={name:{'path':name+'.jsonl','bytes':3,'sha256':training.sha256_file(dataset/(name+'.jsonl'))} for name in ('train','dev')}
            manifest={'dataset_id':'fixture','dataset_schema':'jungle-observation-wld-v1',
                      'config':{},'split_overlap':{},'splits':{**stats,'test':{'path':'test.jsonl'}},
                      'small_train':stats['train']}
            training.write_json(dataset/'manifest.json',manifest)
            view=training_view(dataset,manifest,'full',dataset/'view')
            self.assertEqual(set(view['splits']),{'train','dev'})
            self.assertFalse((dataset/'test.jsonl').exists())

if __name__=='__main__':
    unittest.main()
