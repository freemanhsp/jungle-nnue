"""Independent risks: legacy closure, nesting, and traced three-way preparation."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from jungle_nnue.data.grouping import GameGroups
from jungle_nnue.data.katago_v201 import decode_row
from jungle_nnue.data.research import nested_groups, partition_groups, prepare_research, write_split
from v201_fixtures import raw_row, write_npz

class ResearchDatasetTests(unittest.TestCase):
    def test_transitive_legacy_component_is_forced_train_regardless_of_order(self):
        pairs = [("old", "a"), ("bridge", "a"), ("bridge", "b"), ("new", "b")]
        pairs += [(str(i), str(i)) for i in range(12)]
        results = []
        for order in (pairs, list(reversed(pairs))):
            groups = GameGroups()
            for game, board in order:
                groups.add(game, board)
            results.append(partition_groups(groups, {"old"}, 2630, {"train": .7, "dev": .15, "test": .15}))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0]["old"], results[0]["new"])
        self.assertEqual(results[0]["new"][1], "train")
        self.assertEqual({v[1] for v in results[0].values()}, {"train", "dev", "test"})

    def test_nested_groups_and_insufficient_unseen_material(self):
        groups = {str(i) for i in range(30)}
        small = nested_groups(groups, 2630, 1/3)
        medium = nested_groups(set(reversed(sorted(groups))), 2630, 2/3)
        self.assertEqual(len(small), 10)
        self.assertTrue(small < medium < groups)
        graph = GameGroups()
        graph.add("one", "board")
        with self.assertRaisesRegex(ValueError, "three unseen"):
            partition_groups(graph, set(), 1, {"train": .7, "dev": .15, "test": .15})

    def test_real_preparation_anchors_old_board_without_copying_old_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, legacy = root / "source", root / "legacy"
            (source / "npz").mkdir(parents=True)
            legacy.mkdir()
            raw = []
            for i in range(13):
                row = raw_row({6: [(i % 7, 1 + i // 7)], 13: []})
                g, t = list(row.globals), list(row.targets)
                g[28], t[41] = 1, 10 + i
                raw.append(replace(row, globals=tuple(g), targets=tuple(t)))
            obs = decode_row(raw[0])
            rules = {"scoring": 0, "draw": "draw", "loop": "none"}
            old = {"schema": "jungle-observation-wld-v1", "board": obs.board,
                   "common_globals": obs.common_globals, "history": obs.history, "rules": rules,
                   "target_wld": obs.outcome, "weight": 1, "group_id": "old",
                   "source": {"sha256": "old", "row_zero_based": 0, "training_step": 1, "game_hash": "old"}}
            stats = {n: write_split(legacy / (n + ".jsonl"), [old]) for n in ("train", "dev")}
            (legacy / "manifest.json").write_text(json.dumps({"dataset_id": "legacy",
                "dataset_schema": "jungle-observation-wld-v1", "splits": stats}))
            npz = source / "npz/fixture.npz"
            write_npz(npz, raw)
            config = {"dataset_id": "fixture", "profile": rules, "legacy_dataset_id": "legacy",
                      "split_seed": 2630, "unseen_group_fractions": {"train": .7, "dev": .15, "test": .15},
                      "small_train_fraction": 1/3}
            (source / "manifest.json").write_text(json.dumps({"config": config, "dataset_id": "fixture",
                "members": [{"path": "npz/fixture.npz", "bytes": npz.stat().st_size,
                             "sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
                             "training_step": 1, "archive_member": "fixture.npz"}]}))
            report = prepare_research(source, config, legacy, root / "prepared")
            self.assertEqual(report["candidate_rows"], 13)
            self.assertEqual(sum(s["rows"] for s in report["splits"].values()), 13)
            self.assertFalse(any(report["split_overlap"].values()))
            train = [json.loads(line) for line in (root / "prepared/train.jsonl").read_text().splitlines()]
            self.assertTrue(any(r["source"]["row_zero_based"] == 0 for r in train))
            self.assertTrue(all(r["source"]["sha256"] != "old" for r in train))
            (legacy / "dev.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "legacy split differs"):
                prepare_research(source, config, legacy, root / "changed")

if __name__ == "__main__":
    unittest.main()
