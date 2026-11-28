"""F2-specific padding/dense sum and schema-aware persistence."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from jungle_nnue.features import F2_FEATURE_SCHEMA, extract_features
from jungle_nnue.inference import CPUModel
from jungle_nnue.model import SparseNetwork, feature_batch, load_checkpoint
from jungle_nnue.training import export_model, save_checkpoint
from test_capture_features import position
from test_features import observation


class F2ModelTests(unittest.TestCase):
    def test_flags_dense_sum_checkpoint_and_export(self):
        torch.set_num_threads(1)
        rows = [observation(), position([(0, 1, 1), (1, 1, -8)])]
        features = [extract_features(row, F2_FEATURE_SCHEMA) for row in rows]
        self.assertEqual(features[1].threat_ids, (1961,))
        batch = feature_batch(features)
        self.assertEqual(tuple(batch[0].shape), (2, 32))
        dense = torch.zeros(2, 2016)
        dense[1, 7] = dense[1, 953] = dense[1, 1961] = 1
        model = SparseNetwork(4, F2_FEATURE_SCHEMA)
        with torch.no_grad():
            expected = model.output((dense @ model.pieces.weight + model.context(batch[2])
                                     + model.hidden_bias).clamp(0, 1))
            self.assertTrue(torch.allclose(model(*batch), expected, atol=1e-7))
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = directory / "checkpoint.pt"
            optimizer = torch.optim.Adam(model.parameters())
            save_checkpoint(path, model, optimizer, {"hidden": 4, "feature_schema": F2_FEATURE_SCHEMA},
                            0, torch.Generator(), "fixture")
            restored, _ = load_checkpoint(path)
            self.assertEqual(restored.feature_schema, F2_FEATURE_SCHEMA)
            self.assertTrue(torch.equal(model(*batch), restored(*batch)))
            export = directory / "model.json"
            export_model(export, restored, {})
            cpu = CPUModel.load(export)
            for row, predicted in zip(rows, restored(*batch).softmax(dim=1).tolist()):
                self.assertLess(max(abs(a-b) for a, b in zip(cpu.predict(row), predicted)), 1e-6)
            bad = json.loads(export.read_text())
            bad["schema"] = "jungle-f1-float-json-v1"
            with self.assertRaises(ValueError):
                CPUModel(bad)


if __name__ == "__main__":
    unittest.main()
