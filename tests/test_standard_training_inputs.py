"""Soft-target boundary: terminals bypass the model and confirmation cannot load."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.standard_training_inputs import load
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.rules import Position, initial_position


class TrainingInputTests(unittest.TestCase):
    def test_soft_targets_terminal_exclusion_and_mass_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); manifest={'schema':'jungle-standard-teacher-manifest-v1','splits':{}}
            for split in ('train','dev'):
                p=initial_position(); terminal=Position(p.board,ply=400,no_capture=0)
                rows=[]
                for i,(position,kind) in enumerate(((p,'anchor'),(p,'uniform-alternative'),(terminal,'anchor'))):
                    rows.append({**observation(position,check_terminal=False),'dataset_schema':'jungle-standard-teacher-row-v1',
                                 'id':split+str(i),'position':position.to_dict(),'split':split,'group_id':split,
                                 'episode_id':split,'sample_kind':kind,'target_wld':[.2,.3,.5],'weight':.1})
                path=root/(split+'.jsonl'); path.write_text(''.join(json.dumps(r)+chr(10) for r in rows))
                manifest['splits'][split]={'path':path.name,'sha256':sha256_file(path),'bytes':path.stat().st_size,'rows':3}
            result=load(root,manifest)
            self.assertEqual(len(result['train']),2)
            self.assertEqual([r['weight'] for r in result['train']],[.5,.5])
            self.assertEqual(result['train'][0]['target_wld'],[.2,.3,.5])
            bad=copy.deepcopy(manifest); bad['splits']['confirmation']=bad['splits']['dev']
            with self.assertRaises(ValueError): load(root,bad)

if __name__=='__main__': unittest.main()
