"""Independent risks: bridge quarantine, group weighting, and held-out read boundary."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.research import row_family, write_split
from jungle_nnue.data.supervision_study import historical_audit, partition_expansion, summarize


def row(game, square, piece=1, target=(1,0,0)):
    board=[0]*63
    board[square]=piece
    return {"schema":"jungle-observation-wld-v1","board":board,"history":[[] for _ in range(14)],
            "common_globals":[0.0]*17,"rules":{"scoring":0,"draw":"draw","loop":"none"},
            "target_wld":list(target),"weight":1.0,"group_id":game,
            "source":{"game_hash":game,"training_step":100,"turn_index":0,"sha256":game,"row_zero_based":square}}


class StudyDataTests(unittest.TestCase):
    def test_bridge_to_old_holdout_quarantines_old_train_and_new_rows(self):
        train,held=row('old-train',0),row('old-held',1,2)
        bridge_a,bridge_b=copy.deepcopy(train),copy.deepcopy(held)
        for r in (bridge_a,bridge_b):
            r['source']['game_hash']='bridge'
        fresh=[row(f'new-{i}',7+i,(i%8)+1) for i in range(12)]
        candidates=[(r,row_family(r)) for r in [bridge_a,bridge_b,*fresh]]
        anchors=[(r['source']['game_hash'],row_family(r)) for r in (train,held)]
        result,report=partition_expansion([train],anchors,candidates,19,[])
        self.assertEqual(report['quarantined_old_train_rows'],1)
        self.assertEqual(report['excluded_new_rows_linked_to_any_history'],2)
        self.assertEqual(result['small'],[])
        self.assertTrue(all(not v for v in report['overlap'].values()))
        reverse,_=partition_expansion([train],list(reversed(anchors)),list(reversed(candidates)),19,[])
        self.assertEqual({s:sorted(r['source']['game_hash'] for r in v) for s,v in result.items()},
                         {s:sorted(r['source']['game_hash'] for r in v) for s,v in reverse.items()})

    def test_group_weighted_labels_do_not_count_rows_as_games(self):
        rows=[row('a',0),row('a',1),row('b',7,target=(0,1,0))]
        result=summarize(rows)
        self.assertEqual(result['group_wld'],[.5,.5,0])
        self.assertEqual(result['row_wld'],[2/3,1/3,0])
        self.assertEqual(result['groups'],2)
        self.assertAlmostEqual(sum(s['group_mass'] for s in result['slices']['pieces'].values()),1)

    def test_historical_audit_needs_only_train_dev_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            stats={s:write_split(root/(s+'.jsonl'),[row(s,0 if s=='train' else 7)]) for s in ('train','dev')}
            stats['test']={'path':'NEVER-OPEN','rows':999}
            (root/'manifest.json').write_text(json.dumps({'splits':stats}))
            config={'historical_dataset':'.','historical_manifest_sha256':sha256_file(root/'manifest.json'),
                    'historical_predictions':[]}
            result=historical_audit(root,config)
            self.assertEqual(result['splits']['train']['rows'],1)
            self.assertFalse(result['test_files_opened'])


if __name__=='__main__':
    unittest.main()
