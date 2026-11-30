"""Independent risks: false independence, score perspective, native partial failure."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.data.standard_teacher import board_family, generate_package, label, run_native, unique_cases
from jungle_nnue.engine.rules import initial_position


class StandardTeacherTests(unittest.TestCase):
    def test_standard_histories_and_counter_sensitive_dedup(self):
        root=Path(__file__).resolve().parents[1]
        cfg=json.loads((root/'configs/experiments/standard-teacher-v1.json').read_text())
        cfg['generation'].update(max_plies=4,sample_plies=[2,4])
        package=generate_package(cfg)
        self.assertEqual(package['coverage']['all_history_components']['connected_components'],1)
        self.assertEqual(package['coverage']['sample_branch_components']['connected_components'],1)
        self.assertFalse(package['coverage']['split_created'])
        for c in package['candidates']:
            self.assertEqual(c['history']['initial'],initial_position().to_dict())
            if c['kind']=='alternative':
                parent=next(p for p in package['candidates'] if p['id']==c['parent_id'])
                self.assertEqual(c['history']['moves'][:-1],parent['history']['moves'])
        p=initial_position().to_dict(); q={**p,'ply':2,'no_capture':2}
        from jungle_nnue.engine.verification import digest
        self.assertEqual(board_family(p),board_family(q))
        cases={'candidates':[{'position_sha256':digest(p)},{'position_sha256':digest(q)},{'position_sha256':digest(p)}]}
        self.assertEqual(len(unique_cases(cases)),2)

    def test_wld_side_and_terminal_labels(self):
        response={'state':{'side':1},'winner':None,'search_stages':[{'values':{'white_wld':[.7,.1,.2]}}]}
        self.assertEqual(label({'response':response}),[.1,.7,.2])
        response['state']['side']=-1
        self.assertEqual(label({'response':response}),[.7,.1,.2])
        response['winner']=-1
        self.assertEqual(label({'response':response}),[1.,0.,0.])
        response['winner']=0
        self.assertEqual(label({'response':response}),[0.,0.,1.])

    def test_native_failure_preserves_prefix_and_continues_tail(self):
        req=[{'id':str(i)} for i in range(3)]
        cfg={'limits':{'max_processes':3}}
        manifest={'build':{'binary':'unused'}}
        calls=[]
        def native(command,**kwargs):
            items=[json.loads(s) for s in kwargs['input'].splitlines()]
            calls.append([r['id'] for r in items])
            kwargs['stderr'].write('MODEL_READY fake\n')
            if len(calls)==1:
                kwargs['stdout'].write(json.dumps({'id':'0'})+'\n')
                kwargs['stderr'].write('square outside 0..62\n')
                return subprocess.CompletedProcess(command,1)
            kwargs['stdout'].write(json.dumps({'id':'2'})+'\n')
            return subprocess.CompletedProcess(command,0)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch('jungle_nnue.data.standard_teacher.assets',return_value=(manifest,root)), \
                 patch('jungle_nnue.data.standard_teacher.subprocess.run',side_effect=native), \
                 patch('jungle_nnue.data.standard_teacher.audit_response',return_value={}):
                result=run_native(root,cfg,root/'batch',req,10)
            self.assertEqual(calls,[['0','1','2'],['2']])
            self.assertEqual([r['status'] for r in result['records']],['ok','native_failed','ok'])
            self.assertIsNone(result['records'][1]['response'])
            self.assertTrue((root/'batch/attempt0.responses.jsonl').exists())
            def initialization_failure(command,**kwargs):
                kwargs['stderr'].write('device missing\n')
                return subprocess.CompletedProcess(command,1)
            with patch('jungle_nnue.data.standard_teacher.assets',return_value=(manifest,root)), \
                 patch('jungle_nnue.data.standard_teacher.subprocess.run',side_effect=initialization_failure) as mock:
                failed=run_native(root,cfg,root/'initialization',req,10)
            self.assertEqual(mock.call_count,1)
            self.assertEqual(failed['status_counts'],{'not_run':3})


if __name__=='__main__': unittest.main()
