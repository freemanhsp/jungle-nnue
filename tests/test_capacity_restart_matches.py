"""Independent new risks: wide F1 equations and frozen-player identity."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from jungle_nnue.capacity_restart_matches import SCHEMA, WideF1Evaluator, _models, normalize_config
from jungle_nnue.data.development import sha256_file
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.rules import Position
from jungle_nnue.features import FEATURE_SCHEMA, RULES
from jungle_nnue.inference import CPUModel, MODEL_SCHEMA
from jungle_nnue.restart_matches import inventory

BINDING = {"protocol_sha256": "1" * 64, "condition": "F1-H512-R10", "seed": 1729, "step": 96}


def document(width):
    rng = np.random.default_rng(23)
    shapes = {"pieces": (1008, width), "context": (width, 17), "hidden_bias": (width,),
              "output": (3, width), "output_bias": (3,)}
    return {"schema": MODEL_SCHEMA, "feature_schema": FEATURE_SCHEMA, "rules": RULES,
            "classes": ["win", "loss", "draw"], "activation": "clip_0_1", "source_dtype": "float32",
            "hidden": width, "provenance": BINDING,
            "weights": {k: (rng.normal(size=shape) * .2).tolist() for k, shape in shapes.items()}}


def config():
    structures = ("F1-H64", "F1-H512", "P-H128", "PT-H128")
    names = [s + "-" + d for s in structures for d in ("N", "R10")]
    pairs = [[s + "-R10", s + "-N"] for s in structures]
    pairs += [[s + "-R10", "handcrafted"] for s in structures]
    pairs += [["F1-H512-R10", "F1-H64-R10"], ["PT-H128-R10", "P-H128-R10"]]
    return {"schema": SCHEMA, "players": {n: {"binding": dict(BINDING)} for n in names},
            "matches": {"pairs": pairs, "seed": 73140600, "count": 8, "plies": 16, "model_seed": 1729,
                "max_depth": 2, "max_nodes": 250000, "time_limit": 10, "seconds": 3600,
                "nodes": 40000000, "artifact_bytes": 600000000}}


class CapacityRestartMatchTests(unittest.TestCase):
    def test_wide_f1_matches_independent_scalar_evaluator_for_both_sides(self):
        board = [0] * 63
        for square, piece in {17: 2, 10: -1, 24: 1, 62: -8}.items():
            board[square] = piece
        for width in (64, 512):
            data = document(width); oracle = CPUModel(data)
            fast = WideF1Evaluator(data, {"kind": "f1", "hidden": width}, BINDING)
            for side in (1, -1):
                position = Position(tuple(board), side=side, ply=49, no_capture=13)
                expected = oracle.predict(observation(position))
                np.testing.assert_allclose(fast.probabilities(position), expected, atol=1e-12, rtol=0)
                self.assertAlmostEqual(fast(position), expected[0] - expected[1], places=12)
            with self.assertRaisesRegex(ValueError, "width"):
                WideF1Evaluator(data, {"kind": "f1", "hidden": width + 1}, BINDING)
            with self.assertRaisesRegex(ValueError, "provenance"):
                WideF1Evaluator(data, {"kind": "f1", "hidden": width}, {**BINDING, "seed": 1730})

    def test_inventory_is_160_color_paired_games_and_seed_cannot_be_selected_after_results(self):
        cfg = config(); normalized = normalize_config(cfg); assignments = inventory(normalized)
        self.assertEqual(len(assignments), 160)
        self.assertEqual(len({r["id"] for r in assignments}), 160)
        for a, b in zip(assignments[::2], assignments[1::2]):
            self.assertEqual((a["black"], a["white"]), (b["white"], b["black"]))
        changed = copy.deepcopy(cfg); changed["players"]["PT-H128-R10"]["binding"]["seed"] = 1731
        with self.assertRaisesRegex(ValueError, "predeclared seed"):
            normalize_config(changed)
        changed = copy.deepcopy(cfg); changed["matches"]["pairs"].append(list(reversed(changed["matches"]["pairs"][0])))
        with self.assertRaisesRegex(ValueError, "inventory"):
            normalize_config(changed)

    def test_selected_export_and_aggregate_result_are_both_hash_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); model = root / "model.json"; result = root / "training.json"
            model.write_text(json.dumps(document(64)))
            player = {"path": model.name, "sha256": sha256_file(model),
                      "spec": {"kind": "f1", "hidden": 64}, "binding": BINDING}
            training = json.dumps({"schema": "jungle-capacity-restart-training-result-v1", "trials": [
                {**player, "condition": "student", "seed": 1729, "selected_step": 96}]})
            result.write_text(training)
            cfg = {"players": {"student": player},
                   "training_result": {"path": result.name, "sha256": sha256_file(result)}}
            models, portable = _models(root, cfg)
            self.assertEqual(set(models), {"handcrafted", "student"})
            self.assertEqual(set(portable), {"student"})
            result.write_text(json.dumps({"changed": True}))
            with self.assertRaisesRegex(ValueError, "bound file changed"):
                _models(root, cfg)
            result.write_text(training)
            cfg["players"]["student"]["spec"] = {"kind": "f1", "hidden": 512}
            with self.assertRaisesRegex(ValueError, "selected training trial"):
                _models(root, cfg)
            cfg["players"]["student"]["spec"] = {"kind": "f1", "hidden": 64}
            model.write_text("{}")
            with self.assertRaisesRegex(ValueError, "bound file changed"):
                _models(root, cfg)


if __name__ == "__main__":
    unittest.main()
