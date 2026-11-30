"""Predetermined interactions and asset gates before any E file exists."""
import json
from pathlib import Path
import tempfile
import unittest
from jungle_nnue.data.development import sha256_file
from jungle_nnue.paired_evaluation import primary_effects,frozen_assets


class PairedEvaluationTests(unittest.TestCase):
    def test_six_contrasts_include_direct_interactions_and_capacity_control(self):
        cfg=json.loads((Path(__file__).resolve().parents[1]/'configs/experiments/paired-supervision-v1.json').read_text())
        bases={'presence-h64-hard':.8,'presence-h64-soft':.75,'f1-h64-hard':1.,'f1-h64-soft':.6,
               'shared-h64-hard':1.1,'shared-h64-soft':.55,'f1-h72-soft':.59,'cnn-h64-soft':.5}
        groups={k:{str(s):{'a':v+s*.01,'b':v+s*.01+.2} for s in range(3)} for k,v in bases.items()}
        spec={**cfg['confirmation'],'resamples':100,'family_indices':[0,99]}
        output=primary_effects(groups,spec)
        expected=[-.4,-.35,-.05,-.04,-.15,-.1]
        for item,value in zip(spec['effects'],expected):
            self.assertAlmostEqual(output[item['id']]['mean_group_ce_difference'],value)
            for endpoint in output[item['id']]['family_interval']: self.assertAlmostEqual(endpoint,value)
            self.assertTrue(output[item['id']]['supports_negative_effect'])
        groups['cnn-h64-soft']['0']['c']=1
        with self.assertRaises(ValueError): primary_effects(groups,spec)

    def test_all_weight_assets_verified_without_e_and_tamper_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); run=root/'run'; data=root/'data'; run.mkdir(); data.mkdir()
            write=lambda p,d:p.write_text(json.dumps(d))
            write(data/'manifest.json',{'feasibility':{'passed':True}}); digest=sha256_file(data/'manifest.json')
            trials=[]
            for i in range(30):
                p=run/str(i); p.mkdir(); (p/'selected.pt').write_bytes(b'fixed weights')
                trial={'directory':str(i),'model_id':'f1-h64','target':'hard','seed':i,'selected_step':0,
                       'spec':{'input':'full'},'artifacts':{'selected.pt':{'sha256':sha256_file(p/'selected.pt'),'bytes':13}}}
                trials.append(trial); write(p/'result.json',trial)
            trained={'trials':trials,'e_opened':False,'protocol':{'dataset_manifest_sha256':digest},
                     'provenance':{'code_sha256':{}}}
            write(run/'result.json',trained); result_digest=sha256_file(run/'result.json')
            write(run/'verification.json',{'passed':True,'training_result_sha256':result_digest,'verified_trials':30})
            cfg={'training_run':'run','dataset':'data','dataset_manifest_sha256':digest,
                 'training_result_sha256':result_digest,'training_verification_sha256':sha256_file(run/'verification.json')}
            self.assertEqual(len(frozen_assets(root,cfg)[2]),30)
            self.assertFalse((data/'e.jsonl').exists())
            (run/'29'/'selected.pt').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'checkpoint changed'): frozen_assets(root,cfg)

if __name__=='__main__': unittest.main()
