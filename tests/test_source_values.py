"""Distinct risks: group weighting, source identity, and dev-only provenance."""
import copy
import gzip
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.katago_v201 import RawRow, decode_row
from jungle_nnue.data.research import write_split
from jungle_nnue.data.source_values import selected_observations, verify_identity, value_metrics, run
from v201_fixtures import raw_row, write_npz

ROOT = Path(__file__).resolve().parents[1]


def raw(index=0):
    original = raw_row()
    g, t = list(original.globals), list(original.targets)
    g[28] = 1.
    t[51] = 10 + index*2
    t[57] = .25 + index*.25
    return RawRow(original.packed, tuple(g), tuple(t))


def prepared(value, index, member):
    obs = decode_row(value)
    return {"schema": "jungle-observation-wld-v1", "board": list(obs.board),
        "common_globals": list(obs.common_globals), "history": [list(h) for h in obs.history],
        "target_wld": list(obs.outcome), "weight": obs.row_weight, "group_id": obs.game_hash,
        "rules": {"scoring": 0, "draw": "draw", "loop": "none"},
        "source": {"npz": "fixture.npz", "sha256": member["sha256"],
            "archive_member": member["archive_member"], "training_step": member["training_step"],
            "row_zero_based": index, "game_hash": obs.game_hash, "turn_index": obs.turn_index,
            "visits": obs.visits, "target_origin": obs.target_origin}}


class SourceValueTests(unittest.TestCase):
    def test_nonuniform_group_weight_and_seed_errors_are_not_ensemble_errors(self):
        rows=[]
        for group, weight, target, value in (("a",1,[1,0,0],1.),("a",3,[1,0,0],0.),("b",2,[0,1,0],0.)):
            rows.append({"group_id":group,"weight":weight,"target_wld":target,
                         "raw_nn_winloss":value,"search_wld":[.5,.5,0],
                         "f1_wld":{"1729":[1,0,0],"1730":[0,1,0]}})
        metrics, groups, _ = value_metrics(rows,{"zero":0.})
        self.assertAlmostEqual(metrics["raw_nn"]["group_mse"],.875)
        self.assertAlmostEqual(metrics["raw_nn"]["row_mse"],5/6)
        self.assertEqual(groups["raw_nn"],{"a":.75,"b":1.})
        self.assertEqual(metrics["f1_seed_mean"]["group_mse"],2.)
        self.assertEqual(metrics["zero"]["group_mse"],1.)

    def test_sparse_numeric_read_and_prepared_identity_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"fixture.npz"
            values=[raw(i) for i in range(3)]
            t=list(values[0].targets)
            t[55],t[53]=5.,10.
            values[0]=RawRow(values[0].packed,values[0].globals,tuple(t))
            write_npz(path,values)
            found,count=selected_observations(path,[2,0])
            self.assertEqual(count,3)
            self.assertEqual(found[2][0].raw_nn_winloss,.75)
            self.assertTrue(found[0][1]["initial_hint_row"])
            member={"sha256":sha256_file(path),"archive_member":"step/fixture.npz","training_step":100}
            row=prepared(values[0],0,member)
            verify_identity(row,found[0][0])
            changed=copy.deepcopy(row)
            changed["common_globals"][0]=.1
            with self.assertRaisesRegex(ValueError,"identity"):
                verify_identity(changed,found[0][0])
            for indices in ([3],[0,0],[-1]):
                with self.assertRaises(ValueError):
                    selected_observations(path,indices)

    def test_complete_dev_only_run_rejects_hash_change_and_repeat_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            data,source,training=root/"data",root/"source",root/"training"
            data.mkdir(); (source/"npz").mkdir(parents=True); training.mkdir()
            values=[raw(i) for i in range(3)]
            t=list(values[0].targets)
            t[55],t[53]=5.,10.
            values[0]=RawRow(values[0].packed,values[0].globals,tuple(t))
            file=source/"npz/fixture.npz"
            write_npz(file,values)
            member={"path":"npz/fixture.npz","sha256":sha256_file(file),"bytes":file.stat().st_size,
                    "archive_member":"step/fixture.npz","training_step":100}
            (source/"manifest.json").write_text(json.dumps({"members":[member]}))
            rows=[prepared(v,i,member) for i,v in enumerate(values)]
            stats=write_split(data/"dev.jsonl",rows)
            (data/"manifest.json").write_text(json.dumps({"splits":{"dev":stats,"test":{"path":"NEVER-OPEN"}}}))
            trials=[]
            for seed in (1729,1730,1731):
                folder=training/str(seed); folder.mkdir()
                file=folder/"dev-selected.jsonl.gz"
                with gzip.open(file,"wt") as stream:
                    json.dump({"probabilities":[[.1,.7,.2]]*3},stream)
                trials.append({"model_id":"f1-h64","seed":seed,"directory":str(seed),"selected_step":132,
                               "artifacts":{file.name:{"sha256":sha256_file(file)}}})
            (training/"result.json").write_text(json.dumps({"protocol":{"dataset_manifest_sha256":sha256_file(data/"manifest.json")},
                "trials":trials,"baselines":{"medium":{"row":{"wld":[.1,.2,.7]},"group":{"wld":[.1,.2,.7]}}}}))
            config=json.loads((ROOT/"configs/experiments/source-values-v1.json").read_text())
            config.update(dataset="data",source="source",training="training",rows=3,groups=1,
                dataset_manifest_sha256=sha256_file(data/"manifest.json"),
                source_manifest_sha256=sha256_file(source/"manifest.json"),
                training_result_sha256=sha256_file(training/"result.json"))
            config["bootstrap"]={"resamples":8,"seed":1,"indices":[0,7]}
            protocol=root/"protocol.json"; protocol.write_text(json.dumps(config))
            with patch("jungle_nnue.data.source_values.committed_config",return_value=config), \
                 patch("jungle_nnue.data.source_values.provenance",return_value={"code_sha256":{}}), \
                 patch("builtins.print"):
                result=run(root,protocol,root/"output")
                self.assertEqual(result["rows"],3)
                self.assertFalse(result["test_files_opened"])
                self.assertAlmostEqual(result["metrics"]["f1_seed_mean"]["group_mse"],.16)
                self.assertEqual(result["initial_hint_rows"],1)
                verify=runpy.run_path(str(ROOT/"scripts/verify_source_values.py"))["verify"]
                evidence=verify(root,root/"output",root/"verification.json")
                self.assertEqual(evidence["rows_checked"],3)
                self.assertTrue(evidence["slices_and_wld_verified"])
                changed=copy.deepcopy(result)
                changed["wld_metrics"]["search"]["cross_entropy"]+=.1
                (root/"output/result.json").write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError,"arithmetic"):
                    verify(root,root/"output",root/"other-verification.json")
                with self.assertRaisesRegex(ValueError,"preserve"):
                    run(root,protocol,root/"output")
                file.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError,"predictions changed"):
                    run(root,protocol,root/"other-output")


if __name__=="__main__":
    unittest.main()
