"""New risks only: reserve graph bridges and selected-trial bookkeeping."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from jungle_nnue.data.pikafish_reserve import prepare_task
from jungle_nnue.data.research import row_family, write_split
from jungle_nnue.holdout import assess
from jungle_nnue.pikafish_model import parameter_count
from jungle_nnue.pikafish_training import run_trial
from test_capture_features import position
from test_pikafish_adaptation import specification


def record(game, square, kind=1, target=0):
    row = position([(square % 7, square // 7, kind)])
    row.update(group_id=game, target_wld=[int(i == target) for i in range(3)], weight=1,
               source={"game_hash": game, "sha256": game, "row_zero_based": 0, "training_step": 1})
    return row


class ProtocolTests(unittest.TestCase):
    def test_new_bridge_removed_from_both_splits_and_old_link_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("old", "new", "legacy", "previous"):
                (root / name).mkdir()
            for name, identity in (("old", "katago-none-research-v2"), ("new", "katago-none-pika-reserve-v1")):
                (root / name / "manifest.json").write_text(json.dumps({"config": {"dataset_id": identity},
                    "members": [{"archive_member": name + ".npz"}]}))
            old = [record("a", 7), record("b", 14), record("keep-train", 0, 8), record("keep-dev", 62, 3)]
            for name, identity, splits in (("legacy", "katago-none-development-v1", {"train": [record("legacy", 21, 4)], "dev": [record("legacy", 21, 4)]}),
                    ("previous", "katago-none-research-v2", {"train": [old[0], old[2]], "dev": [old[1], old[3]]})):
                stats = {split: write_split(root / name / (split + ".jsonl"), rows) for split, rows in splits.items()}
                (root / name / "manifest.json").write_text(json.dumps({"dataset_id": identity, "splits": stats}))
            fresh = [record("bridge", 7), record("bridge", 14)]
            # x=0 yields distinct mirror families, across ranks and three piece kinds.
            fresh += [record("new" + str(i), (i % 9) * 7, -(2 + i // 9)) for i in range(32)]
            def candidates(source, config):
                values = old if source.name == "old" else fresh
                return [(r, row_family(r)) for r in values], len(values), Counter(), source / "manifest.json"
            original_read = Path.read_text
            def guarded(path, *args, **kwargs):
                self.assertNotEqual(path.name, "test.jsonl", "historical test should stay unopened")
                return original_read(path, *args, **kwargs)
            with patch("jungle_nnue.data.pikafish_reserve.collect_candidates", candidates), patch.object(Path, "read_text", guarded):
                report = prepare_task(root / "old", root / "new", root / "legacy", root / "previous", root / "output")
            self.assertEqual(report["bridge_rows_removed"], {"train": 1, "dev": 1})
            self.assertEqual(report["excluded_new_rows_linked_to_history"], 2)
            self.assertEqual(report["splits"]["test"]["groups"], 32)
            self.assertFalse(any(report["split_overlap"].values()))
            self.assertFalse(report["historical_test_file_opened"])
            with self.assertRaisesRegex(ValueError, "preserve"):
                prepare_task(root / "old", root / "new", root / "legacy", root / "previous", root / "output")

    def test_trial_selects_earliest_dev_minimum_and_scores_saved_probabilities(self):
        torch.set_num_threads(1)
        rows = {"train": [record("tr" + str(i), 7 + i, target=i % 3) for i in range(6)],
                "dev": [record("dv" + str(i), 35 + i, target=i) for i in range(3)]}
        settings = {"epochs": 2, "batch_size": 4, "learning_rate": .003, "evaluation_batch_size": 4,
                    "train_probe_rows": 2, "cpu_probability_tolerance": 1e-5, "timing_rows": 2, "timing_repeats": 1}
        with tempfile.TemporaryDirectory() as directory:
            for architecture, heads in (("context_linear", 1), ("pika_tail", 16)):
                spec = specification(architecture=architecture, heads=heads)
                item = {"id": architecture, "spec": spec}
                folder = Path(directory) / architecture
                result = run_trial(rows, item, 1729, settings, folder, {})
                dev = [r for r in result["history"] if r["split"] == "dev"]
                expected = min(dev, key=lambda r: r["equal_group_cross_entropy"])
                self.assertEqual(result["selected_epoch"], expected["epoch"])
                self.assertEqual(result["parameter_count"], parameter_count(spec))
                saved = [json.loads(line) for line in (folder / "dev-predictions.jsonl").read_text().splitlines()]
                scores, groups = assess(saved, [r["cpu_wld"] for r in saved])
                self.assertLess(abs(scores["equal_group_cross_entropy"] - result["final_metrics"]["dev"]["equal_group_cross_entropy"]), 1e-6)
                self.assertEqual(groups, result["dev_group_ce"])
                self.assertEqual(result["verification"]["compared_rows"], 5)
                self.assertEqual(result["verification"]["restored_max_probability_error"], 0)
                self.assertFalse(result["test_file_opened"])


if __name__ == "__main__":
    unittest.main()
