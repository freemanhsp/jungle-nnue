"""Independent component isolation and one tiny traced dataset preparation."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from jungle_nnue.data.development import prepare_development
from jungle_nnue.data.grouping import GameGroups
from v201_fixtures import raw_row, write_npz


class DevelopmentTests(unittest.TestCase):
    def test_component_split_is_order_independent_and_keeps_linked_games_together(self):
        pairs = [("a", "board1"), ("b", "board2"), ("c", "board3"),
                 ("b", "board1"), ("d", "board4")]
        first, second = GameGroups(), GameGroups()
        for game, board in pairs:
            first.add(game, board)
        for game, board in reversed(pairs):
            second.add(game, board)
        a = first.split_assignments(1729, 0.8)
        self.assertEqual(a, second.split_assignments(1729, 0.8))
        self.assertEqual(a["a"], a["b"])
        self.assertEqual({x[1] for x in a.values()}, {"train", "dev"})

    def test_one_component_cannot_be_split_into_independent_groups(self):
        groups = GameGroups()
        groups.add("a", "same")
        groups.add("b", "same")
        with self.assertRaisesRegex(ValueError, "two independent"):
            groups.split_assignments(1729, 0.8)

    def test_preparation_preserves_sources_and_detects_input_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            (source / "npz").mkdir(parents=True)
            rows = []
            for i in range(4):
                raw = raw_row({6: [(1 + i, 7)]})
                globals_, targets = list(raw.globals), list(raw.targets)
                globals_[28] = 1  # NONE
                globals_[25] = 0.35
                targets[41] = 10 + i
                rows.append(replace(raw, globals=tuple(globals_), targets=tuple(targets)))
            npz = source / "npz" / "fixture.npz"
            write_npz(npz, rows)
            config = {"schema_version": 1, "dataset_id": "fixture",
                      "profile": {"scoring": 0, "draw": "draw", "loop": "none"},
                      "split_seed": 1729, "train_fraction": 0.8}
            manifest = {"config": config, "dataset_id": "fixture",
                        "members": [{"path": "npz/fixture.npz", "bytes": npz.stat().st_size,
                        "sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
                        "training_step": 100, "archive_member": "fixture/fixture.npz"}]}
            (source / "manifest.json").write_text(json.dumps(manifest))
            output = root / "dataset"
            report = prepare_development(source, config, output)
            self.assertEqual(report["candidate_rows"], 4)
            self.assertEqual(report["split_overlap"], {"shared_games": 0, "shared_board_reflection_families": 0})
            self.assertEqual(sorted(s["rows"] for s in report["splits"].values()), [1, 3])
            record = json.loads((output / "train.jsonl").read_text().splitlines()[0])
            self.assertAlmostEqual(record["common_globals"][-1], 0.35, places=6)
            self.assertEqual(record["source"]["training_step"], 100)
            self.assertEqual(record["source"]["target_origin"], "main_game")
            npz.write_bytes(npz.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "differs from recorded"):
                prepare_development(source, config, root / "changed-output")


if __name__ == "__main__":
    unittest.main()
