"""Only new risks: nested selection/additive weighting and saved epoch trajectories."""
import gzip
import json
import math
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from jungle_nnue.data.research import write_split
from jungle_nnue.data.development import sha256_file
from jungle_nnue.stability_diagnostics import head_contributions, head_support, nested_rows, ordered_groups, row_order_sha256
from jungle_nnue.stability_training import load_views, run_trial
from test_capture_features import position

verifier_spec = importlib.util.spec_from_file_location("stability_verifier", Path(__file__).resolve().parents[1] / "scripts/verify_stability_results.py")
verifier = importlib.util.module_from_spec(verifier_spec)
verifier_spec.loader.exec_module(verifier)


def row(group, pieces, target=0, weight=1):
    r = position(pieces)
    r.update(group_id=group, target_wld=[int(i == target) for i in range(3)], weight=weight,
             source={"game_hash": group, "sha256": group, "training_step": 1, "row_zero_based": len(pieces)})
    return r


class StabilityTrainingTests(unittest.TestCase):
    def test_nested_components_and_unequal_group_contributions(self):
        rows = [row("a", [], weight=1), row("a", [(0, 1, 1), (0, 2, 7)], weight=3),
                row("b", [], target=1, weight=2)]
        ordered = ordered_groups(rows, 2642)
        self.assertEqual(ordered, ordered_groups(rows[::-1], 2642))
        small = nested_rows(rows, ordered[:1])
        self.assertEqual(small, [r for r in rows if r["group_id"] == ordered[0]])
        p = [[.5, .25, .25], [.25, .5, .25], [.25, .5, .25]]
        d = head_contributions(rows, p, [12])
        # a has weights 1:3; b has one row. Each component has mass 1/2.
        self.assertAlmostEqual(d["full_head_ce_contributions"][0], .625 * math.log(2))
        self.assertAlmostEqual(d["full_head_ce_contributions"][12], .375 * math.log(4))
        self.assertAlmostEqual(d["rare_group_mass"], .375)
        self.assertAlmostEqual(d["equal_group_cross_entropy"], 1.375 * math.log(2))
        self.assertAlmostEqual(sum(d["full_head_group_mass"]), 1.)
        score, independent = verifier.calculate(rows, p, [0, 12, 0], [12])
        self.assertAlmostEqual(score["equal_group_cross_entropy"], 1.375 * math.log(2))
        self.assertAlmostEqual(independent["rare_ce_contribution"], .375 * math.log(4))
        self.assertEqual(head_support(rows)["0"]["groups"], 2)
        self.assertEqual(head_support(rows)["12"]["groups"], 1)
        with self.assertRaisesRegex(ValueError, "present"):
            nested_rows(rows, ["missing"])

    def test_short_shared_smoothed_trial_binds_trajectory_and_train_dev_only(self):
        torch.set_num_threads(1)
        rows = {"train": [row(f"tr{i}", [(0, 1 + i, 1)], i % 3) for i in range(6)],
                "dev": [row(f"dv{i}", [(6, 3 + i, -6)], i) for i in range(3)]}
        settings = {"epochs": 2, "batch_size": 4, "learning_rate": .003, "evaluation_batch_size": 4,
                    "train_probe_rows": 2, "cpu_probability_tolerance": 1e-5, "timing_rows": 2, "timing_repeats": 1}
        item = {"id": "tiny", "spec": {"features": {"relations": "none", "position_buckets": False, "mirror": False},
                "hidden": 4, "tail": 16, "head_layout": "rat_jump_pair", "head_mode": "shared_residual"},
                "optimizer": "AdamW", "weight_decay": .1, "label_smoothing": .1, "train_size": "full"}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            splits = {s: write_split(root / (s + ".jsonl"), r) for s, r in rows.items()}
            (root / "manifest.json").write_text(json.dumps({"dataset_id": "tiny", "splits": splits}))
            groups = ordered_groups(rows["train"], 2642)
            rare = [int(h) for h, v in head_support(rows["train"]).items() if v["groups"] <= 10]
            p = {"dataset_id": "tiny", "dataset_manifest_sha256": sha256_file(root / "manifest.json"),
                 "nested_seed": 2642, "nested_groups": {"small": groups[:111], "medium": groups[:223], "full": groups},
                 "train_order_sha256": {s: row_order_sha256(rows["train"]) for s in ("small", "medium", "full")},
                 "dev_order_sha256": row_order_sha256(rows["dev"]), "rare_heads": rare, "rare_max_train_groups": 10}
            original = Path.open
            def guarded(path, *args, **kwargs):
                self.assertNotEqual(path.name, "test.jsonl")
                return original(path, *args, **kwargs)
            with patch.object(Path, "open", guarded):
                views, _ = load_views(root, p)
                result = run_trial(views["full"], item, 1729, settings, root / "trial", {"test": "fixture"}, rare)
            dev = [r for r in result["history"] if r["split"] == "dev"]
            self.assertEqual(result["selected_epoch"], min(dev, key=lambda r: r["equal_group_cross_entropy"])["epoch"])
            self.assertEqual(result["verification"]["compared_rows"], 5)
            with gzip.open(root / "trial/dev-trajectory.jsonl.gz", "rt") as stream:
                trajectory = [json.loads(line) for line in stream]
            self.assertEqual(trajectory[0]["dev_metadata_sha256"], sha256_file(root / "trial/dev-metadata.jsonl"))
            self.assertEqual([r["epoch"] for r in trajectory[1:]], [0, 1, 2])
            selected = [json.loads(line) for line in (root / "trial/dev-predictions.jsonl").read_text().splitlines()]
            self.assertEqual([r["torch_wld"] for r in selected], trajectory[result["selected_epoch"] + 1]["probabilities"])
            for epoch in range(3):
                self.assertAlmostEqual(result["diagnostics"][str(epoch)]["equal_group_cross_entropy"], dev[epoch]["equal_group_cross_entropy"])
            self.assertFalse(result["test_file_opened"])


if __name__ == "__main__":
    unittest.main()
