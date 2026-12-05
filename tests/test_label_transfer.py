"""Transfer authority, selected audits and interrupted controller recovery."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.data.katago_v201 import board_family
from jungle_nnue.data.label_production import exact_terminal, export_rows, verify_store
from jungle_nnue.data.label_store import LabelStore
from jungle_nnue.data.label_transfer import POLICY, checked_transfer_task, digest, verify_transfer
from jungle_nnue.data.label_transfer_pipeline import prepare, run, status, checkpoint_exports
from jungle_nnue.engine.game import position_hash
from jungle_nnue.engine.rules import Position, initial_position, legal_moves, play


class TransferTests(unittest.TestCase):
    def bundle(self, root, count=3):
        folder = root / 'input'
        folder.mkdir()
        seal = {'schema':'jungle-npz-recovery-seal-v1', 'policy':POLICY,
                'protection_sha256':'a'*64,
                'archive':{'prior_verified_sha256':'b'*64, 'source_revision':'c'*40}}
        seal['sha256'] = digest(seal)
        tasks = []
        original = initial_position()
        for index in range(count):
            if index:
                original = play(original, legal_moves(original)[0])
            p = Position(tuple(v * original.side for v in original.board))
            sha, game = format(index, '064x'), format(index, '032x')
            candidate = 'npz:' + sha + ':0'
            key = hashlib.sha256(bytes(v+8 for v in p.board)).hexdigest()
            proof = {'source':'katago-animalchess-npz-restart','source_game_id':'katago-animalchess:game:'+game,
                'candidate_id':candidate,'original_role':'train','npz_sha256':sha,'row_zero_based':0,
                'seal_sha256':seal['sha256'],'protection_sha256':'a'*64,'archive_sha256':'b'*64,
                'source_revision':'c'*40,'registry_state_key':key,'family':board_family(p.board,0,'draw','none'),
                'restart_policy':POLICY,'history_origin':'explicit-new-initial-board',
                'original_history_available':False,'original_ply':None,'original_no_capture':None,
                'original_side_absolute':None,'source_labels_reused':False,'source_stage':0,
                'source_chosen_square':None,'stage1_selection_removed':False,'archive_member':'part.npz'}
            tasks.append({'schema':'jungle-label-task-v1','role':'train',
                'group_id':'npz-component:'+seal['sha256']+':'+game,
                'request':{'id':candidate,'initial':p.to_dict(),'moves':[],'mode':'root','visits':64},
                'position':p.to_dict(),'position_sha256':position_hash(p),'provenance':proof})
        tasks.sort(key=lambda t:t['provenance']['registry_state_key'])
        teacher = {'model_sha256':'d'*64,'target':'source-root-search-wld-stm','rules':'scoring0-DRAW-NONE-400-200'}
        (folder/'tasks.jsonl').write_text(''.join(json.dumps(t)+chr(10) for t in tasks))
        (folder/'source-seal.json').write_text(json.dumps(seal))
        (folder/'mac-teacher-spec.json').write_text(json.dumps(teacher))
        (folder/'README.md').write_text('completed producer validation')
        manifest = {'schema':'jungle-label-request-transfer-bundle-v1','role':'train','label_status':'unlabeled',
            'mode':'root','visits':64,'restart_policy':POLICY,'rows':count,
            'all_registry_preparation_proofs_verified':True,'candidate_overlap_with_mac_batch':0,
            'state_overlap_with_mac_batch':0,'request_overlap_with_mac_jobs':0,
            'seal_sha256':seal['sha256'],'protection_sha256':'a'*64,'archive_sha256':'b'*64,
            'after_state_key':'','first_state_key':tasks[0]['provenance']['registry_state_key'],
            'last_state_key':tasks[-1]['provenance']['registry_state_key'],'source_games':count,
            'components':count,'source_members':1,'maximum_rows_per_component':1,
            'source_stage_counts':{'0':count},
            'files':[{'path':p.name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                     for p in folder.iterdir()]}
        (folder/'manifest.json').write_text(json.dumps(manifest))
        return tasks, manifest, seal

    def test_transfer_rejects_changed_history_source_identity_and_duplicate_states(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tasks, manifest, seal = self.bundle(root)
            self.assertEqual(verify_transfer(root/'input')['rows'], 3)
            for field in ('history', 'seal', 'candidate'):
                task = deepcopy(tasks[0])
                if field == 'history':
                    task['request']['initial']['ply'] = task['position']['ply'] = 1
                    task['position_sha256'] = position_hash(Position.from_dict(task['position']))
                elif field == 'seal': task['provenance']['seal_sha256'] = 'f'*64
                else: task['provenance']['candidate_id'] = 'changed'
                with self.subTest(field=field), self.assertRaises(ValueError):
                    checked_transfer_task(task, manifest, seal)
            with (root/'input/tasks.jsonl').open('a') as stream:
                stream.write(json.dumps(tasks[-1])+chr(10))
            p = root/'input/tasks.jsonl'
            for item in manifest['files']:
                if item['path'] == 'tasks.jsonl':
                    item.update(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            (root/'input/manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'duplicate|out-of-order'):
                verify_transfer(root/'input')

    def test_selected_audit_does_not_claim_unselected_corrupt_labels_are_verified(self):
        with tempfile.TemporaryDirectory() as temporary, LabelStore(Path(temporary)/'labels.db') as store:
            p = replace(initial_position(), ply=400)
            spec = {'protocol_path':'test.json'}
            keys = []
            for visits in (32,64):
                req = {'id':str(visits),'initial':p.to_dict(),'moves':[],'mode':'root','visits':visits}
                raw, target, evidence = exact_terminal(req,p)
                job = store.enqueue(req,spec,{'source':'test','source_game_id':'g','candidate_id':str(visits),
                    'position':p.to_dict(),'position_sha256':position_hash(p)},role='train',group_id='g')
                claim = store.claim('test',request_key=job['request_key'])
                store.complete(job['request_key'],claim['token'],raw,evidence,target)
                keys.append(job['request_key'])
            store.connection.execute('UPDATE labels SET target_wld_json=? WHERE request_key=?',('[1,0,0]',keys[0]))
            with patch('jungle_nnue.data.label_production.teacher_binding',return_value=({},spec)):
                selected = verify_store(store,Path(temporary),request_keys=[keys[1]])
                self.assertEqual(selected['verified_labels'],1)
                with self.assertRaises(ValueError): verify_store(store,Path(temporary))
            self.assertEqual(len(list(export_rows(store,request_keys=[keys[1]]))),1)
            with self.assertRaises(ValueError): list(export_rows(store,request_keys=[keys[1],keys[1]]))

    def test_controller_keeps_committed_labels_and_resumes_only_pending_jobs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.bundle(root)
            cfg = {'bundle':'input','db':'labels.db','exports':'exports','runs':'runs',
                'teacher':'teacher.json','expected_rows':3,'gate_labels':1,'batch_labels':2,
                'segment_seconds':60,'total_teacher_seconds':600,'max_artifact_bytes':10**8,'reserve_free_bytes':0}
            spec = {'backend':'cuda','precision':'fp32','model_sha256':'d'*64,'protocol_path':'teacher.json'}
            claimed = []
            calls = 0
            def worker(project,db,protocol,*,max_labels,seconds,output):
                nonlocal calls
                calls += 1
                done = 0
                with LabelStore(db) as store:
                    for _ in range(max_labels):
                        item = store.claim('fake',lease_seconds=60)
                        if item is None: break
                        claimed.append(item['request_key'])
                        store.complete(item['request_key'],item['token'],{'id':item['request']['id']},
                            {'origin':'test'},[.2,.3,.5])
                        done += 1
                errors = [{'type':'KeyboardInterrupt','retryable':True}] if calls == 1 else []
                return {'completed':done,'teacher_calls':done,'elapsed_seconds':.1,'errors':errors}
            (root/'plan.json').write_text(json.dumps(cfg))
            with (patch('jungle_nnue.data.label_transfer_pipeline.configuration',return_value=cfg),
                 patch('jungle_nnue.data.label_transfer_pipeline.teacher_binding',return_value=({},spec)),
                 patch('jungle_nnue.data.label_transfer_pipeline.subprocess.check_output',return_value='test-commit'),
                 patch('jungle_nnue.data.label_transfer_pipeline.work',side_effect=worker),
                 patch('jungle_nnue.data.label_transfer_pipeline.verify_store',return_value={'passed':True})):
                prepare(root,root/'plan.json')
                first = run(root,root/'plan.json',root/'run-1')
                self.assertEqual(first['progress']['stats']['done'],1)
                self.assertFalse((root/'labels.db.controller.lock').exists())
                second = run(root,root/'plan.json',root/'run-2')
                self.assertEqual(second['status'],'complete')
                self.assertEqual(second['exports']['rows'],3)
                self.assertEqual(len(claimed),len(set(claimed)))
                self.assertEqual(status(root,root/'plan.json')['stats']['done'],3)


if __name__ == '__main__':
    unittest.main()
