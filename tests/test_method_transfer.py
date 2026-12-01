"""Checkpoint identity and inventory-control risks specific to transfer."""
import tempfile
import unittest
from pathlib import Path
import torch
import json
import numpy as np
from jungle_nnue.data.development import sha256_file
from jungle_nnue.method_transfer import source_model, decision_sets, scores, Evaluator
from jungle_nnue.training import export_model
from jungle_nnue.standard_training import SPECS
from jungle_nnue.supervision_training import StudyNetwork, digest_state


class TransferContract(unittest.TestCase):
    def test_portable_hash_does_not_replace_condition_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);model=StudyNetwork(SPECS['f1-h64'])
            provenance={'condition':'transfer','seed':1729,'step':64,'protocol_sha256':'a'*64}
            export_model(root/'model.json',model.core,provenance)
            item={'path':'model.json','sha256':sha256_file(root/'model.json'),'condition':'n32-transfer',
                  'model_condition':'transfer','seed':1729,'selected_step':64,'protocol_sha256':'a'*64}
            Evaluator(root,item)
            with self.assertRaisesRegex(ValueError,'identity'):
                Evaluator(root,{**item,'seed':1730})

    def test_numpy_predictions_produce_serializable_metrics(self):
        rows=[{'id':'x','target_wld':[.2,.3,.5],'weight':1.,'group_id':'g'}]
        result=scores(rows,np.asarray([[.3,.3,.4]],dtype=np.float32),[])
        self.assertGreater(json.loads(json.dumps(result))['metrics']['teacher_kl'],0)

    def test_old_checkpoint_identity_and_strict_translation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); path=root/'old.pt'; original=StudyNetwork(SPECS['f1-h64'])
            torch.save({'schema':'jungle-paired-value-checkpoint-v1','spec':original.spec,
                        'state':original.state_dict(),'selected_step':128},path)
            item={'path':'old.pt','sha256':sha256_file(path),'selected_step':128}
            self.assertEqual(digest_state(original),digest_state(source_model(root,item)))
            with self.assertRaisesRegex(ValueError,'contract'):
                source_model(root,{**item,'selected_step':64})
            path.write_bytes(path.read_bytes()+b'stale')
            with self.assertRaisesRegex(ValueError,'changed'):
                source_model(root,item)

    def test_same_inventory_is_independent_of_piece_location(self):
        rows=[{'id':'a','position':{'board':[1,0,-8]}},
              {'id':'b','position':{'board':[0,1,-8]}},
              {'id':'c','position':{'board':[0,1,0]}}]
        ds=[{'children':['a','b']},{'children':['a','c']},{'children':['a','absent']}]
        actual=decision_sets(rows,ds)
        self.assertEqual([d['same_inventory'] for d in actual],[True,False])


if __name__=='__main__': unittest.main()
