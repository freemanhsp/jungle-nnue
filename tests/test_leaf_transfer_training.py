"""Small independent-risk checks; no teacher, experiment arrays or real training."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from jungle_nnue.data.development import sha256_file
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.rules import initial_position
from jungle_nnue.leaf_transfer_training import load, measure, probabilities, _exposure
from jungle_nnue.scale_training import epoch_batches


class LeafTrainingTests(unittest.TestCase):
    def row(self, identifier, role, group, weight, kind="ordinary", target=None):
        position = initial_position()
        return {**observation(position), "dataset_schema": "jungle-standard-teacher-row-v1",
                "position": position.to_dict(), "id": identifier, "split": role,
                "group_id": group, "episode_id": group + "-episode",
                "sample_kind": kind, "weight": weight,
                "target_wld": [1., 0., 0.] if target is None else target}

    def write(self, root, name, rows):
        path = root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return {"path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path), "rows": len(rows)}

    def test_explicit_weights_survive_kind_and_episode_categories(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train = [self.row("a", "train", "g1", .9, "anchor"),
                     self.row("b", "train", "g1", .1, "leaf"),
                     self.row("c", "train", "g2", 1.)]
            dev = [self.row("d", "dev", "gd", 1.)]
            manifest = {"splits": {"O": self.write(root, "train.jsonl", train),
                "dev": self.write(root, "dev.jsonl", dev),
                "confirmation": {"path": "must-never-be-opened.jsonl"}}}
            loaded = load(root, manifest, "O")
            self.assertEqual([r["weight"] for r in loaded["train"]], [.9, .1, 1.])
            with self.assertRaisesRegex(ValueError, "unsupported"):
                load(root, manifest, "confirmation")

    def test_loader_rejects_cross_role_components_and_invalid_soft_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train = [self.row("a", "train", "same", 1.)]
            manifest = {"splits": {"L": self.write(root, "train.jsonl", train),
                "dev": self.write(root, "dev.jsonl", [self.row("d", "dev", "same", 1.)])}}
            with self.assertRaisesRegex(ValueError, "overlap"):
                load(root, manifest, "L")
            train[0]["target_wld"] = [1., 1., 0.]
            manifest["splits"]["L"] = self.write(root, "train.jsonl", train)
            manifest["splits"]["dev"] = self.write(root, "dev.jsonl", [self.row("d", "dev", "other", 1.)])
            with self.assertRaisesRegex(ValueError, "invalid"):
                load(root, manifest, "L")

    def test_evaluation_bounds_batches_and_keeps_input_order(self):
        class FakeEvaluator:
            def __init__(self):
                self.sizes = []
            def eval(self):
                return self
            def __call__(self, values):
                self.sizes.append(len(values))
                return torch.stack((values, -values, torch.zeros_like(values)), 1)
        evaluator = FakeEvaluator(); inputs = (torch.arange(7, dtype=torch.float32),)
        result = probabilities(evaluator, inputs, {"kind": "f1"}, 3)
        self.assertEqual(evaluator.sizes, [3, 3, 1])
        self.assertEqual(result.shape, (7, 3))
        self.assertTrue(np.all(np.diff(result[:, 0]) > 0))
        with self.assertRaisesRegex(ValueError, "1..256"):
            probabilities(evaluator, inputs, {"kind": "f1"}, 257)

    def test_strata_are_scored_separately_by_component(self):
        rows = [self.row("o", "dev", "g", .5, "ordinary", [1., 0., 0.]),
                self.row("l", "dev", "g", .5, "leaf", [0., 1., 0.])]
        p = np.asarray([[.8, .1, .1], [.1, .5, .4]])
        measured = measure(rows, p, [])
        self.assertAlmostEqual(measured["strata"]["O"]["teacher_kl"], -np.log(.8))
        self.assertAlmostEqual(measured["strata"]["L"]["teacher_kl"], -np.log(.5))
        self.assertAlmostEqual(measured["metrics"]["teacher_kl"], (-np.log(.8) - np.log(.5)) / 2)

    def test_exposure_digest_checks_seed_and_complete_epoch_membership(self):
        settings = {"batch_size": 64, "epochs": [0, 1, 2]}
        result = _exposure(65, settings, 17)
        self.assertEqual((result["steps"], result["samples_seen"]), (4, 130))
        self.assertNotEqual(result["order_sha256"], _exposure(65, settings, 18)["order_sha256"])
        batches = epoch_batches(65, 64, torch.Generator().manual_seed(17))
        self.assertEqual(sorted(torch.cat(batches).tolist()), list(range(65)))


if __name__ == "__main__":
    unittest.main()
