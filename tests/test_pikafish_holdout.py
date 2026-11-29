"""Frozen inventory/file boundary and complete tiny evaluator integration."""
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.research import write_split
from jungle_nnue.pikafish_holdout import MODEL_IDS, run_holdout, verify_sources
from jungle_nnue.pikafish_inference import MODEL_SCHEMA
from test_pikafish_adaptation import specification
from test_pikafish_protocol import record


class HoldoutTests(unittest.TestCase):
    def test_freeze_gate_and_complete_saved_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, training = root / "data", root / "training"
            data.mkdir()
            training.mkdir()
            rows = [record("a", 7, target=0), record("b", 14, target=1)]
            stats = write_split(data / "test.jsonl", rows)
            manifest = {"dataset_id": "pikafish-task-v1", "split_overlap": {"train_test": 0}, "splits": {"test": stats}}
            (data / "manifest.json").write_text(json.dumps(manifest))
            spec = specification(architecture="context_linear")
            model = {"schema": MODEL_SCHEMA, "classes": ["win", "loss", "draw"], "spec": spec,
                     "weights": {"context.weight": [[0.] * 17 for _ in range(3)],
                                 "context.bias": [math.log(.6), math.log(.3), math.log(.1)]}}
            models, trials = [], []
            for name in MODEL_IDS:
                for seed in (1729, 1730, 1731):
                    identity = name + "-seed" + str(seed)
                    folder = training / identity
                    folder.mkdir()
                    (folder / "model.json").write_text(json.dumps(model))
                    (folder / "checkpoint.pt").write_bytes(b"fixed")
                    (folder / "result.json").write_text("{}")
                    item = {"model_id": name, "seed": seed, "run_path": identity, "selected_epoch": 1,
                            **{key: sha256_file(folder / path) for key, path in (
                                ("result_sha256", "result.json"), ("model_sha256", "model.json"), ("checkpoint_sha256", "checkpoint.pt"))}}
                    models.append(item)
                    trials.append({**item, "id": identity})
            source = {"experiment_id": "pikafish-adaptation-v1", "test_file_opened": False, "trials": trials,
                      "protocol": {"models": [{"id": name, "spec": spec} for name in MODEL_IDS]},
                      "training_priors": {"training_row_prior": [.5, .25, .25], "training_group_prior": [.5, .25, .25]}}
            (training / "result.json").write_text(json.dumps(source))
            protocol = {"experiment_id": "pikafish-adaptation-holdout-v1", "seeds": [1729, 1730, 1731],
                "primary_metric": "equal_group_cross_entropy", "primary_comparisons": [["combo_full", "f1"], ["combo_full", "f1_capacity"]],
                "no_retraining_for_holdout": True, "bootstrap": {"resamples": 2000, "seed": 2631, "percentile_indices": [49, 1949]},
                "models": models, "test_split": stats, "dataset_manifest_sha256": sha256_file(data / "manifest.json"),
                "training_result_sha256": sha256_file(training / "result.json")}
            path = root / "protocol.json"
            path.write_text(json.dumps(protocol))
            def git(*args):
                subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
            git("init", "-q")
            git("add", ".")
            with self.assertRaisesRegex(ValueError, "commit holdout"):
                verify_sources(data, training, path, root)
            git("-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "freeze")
            original = Path.read_text
            def no_test(path, *args, **kwargs):
                self.assertNotEqual(path.name, "test.jsonl")
                return original(path, *args, **kwargs)
            with patch.object(Path, "read_text", no_test):
                verify_sources(data, training, path, root)
            # Keep weights outside fake Git so the specific hash gate is exercised.
            git("rm", "-r", "--cached", "training")
            (root / ".gitignore").write_text("training/\n")
            git("add", ".gitignore")
            git("-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "ignore outputs")
            changed = training / models[0]["run_path"] / "model.json"
            saved = changed.read_bytes()
            changed.write_text("changed")
            with self.assertRaisesRegex(ValueError, "frozen model identity"):
                verify_sources(data, training, path, root)
            changed.write_bytes(saved)
            actual_root = Path(__file__).resolve().parents[1]
            with patch("jungle_nnue.pikafish_holdout.verify_sources", return_value=(protocol, manifest, source)), patch("builtins.print"):
                evaluated = run_holdout(data, training, path, root / "output", actual_root)
            self.assertEqual(len(evaluated["trials"]), 39)
            expected = (-math.log(.6) - math.log(.3)) / 2
            self.assertAlmostEqual(evaluated["aggregate"]["combo_full"]["seed_mean"]["equal_group_cross_entropy"], expected)
            self.assertEqual(evaluated["primary_comparisons"]["combo_full_minus_f1"]["bootstrap_percentile_95_interval"], [0, 0])
            self.assertFalse(evaluated["full_combination_supports_both_controls"])
            with self.assertRaisesRegex(ValueError, "preserve"):
                run_holdout(data, training, path, root / "output", actual_root)


if __name__ == "__main__":
    unittest.main()
