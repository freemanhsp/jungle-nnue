"""Hand-specified relation identity, location sharing, and schema integration."""
import json
from pathlib import Path
import tempfile
import unittest
import torch
from jungle_nnue.features import SHARED_FEATURE_SCHEMA, extract_features
from jungle_nnue.inference import CPUModel
from jungle_nnue.model import SparseNetwork, feature_batch, load_checkpoint
from jungle_nnue.training import export_model, save_checkpoint
from test_capture_features import position

class SharedFeatureTests(unittest.TestCase):
    def test_relation_shares_locations_but_retains_attackers_and_sides(self):
        first = extract_features(position([(0, 1, 1), (1, 1, -8)]), SHARED_FEATURE_SCHEMA)
        moved = extract_features(position([(5, 6, 1), (6, 6, -8)]), SHARED_FEATURE_SCHEMA)
        self.assertEqual(first.threat_ids, (1079,))
        self.assertEqual(moved.threat_ids, first.threat_ids)
        self.assertNotEqual(first.piece_ids, moved.piece_ids)
        reversed_ = extract_features(position([(0, 1, -1), (1, 1, 8)]), SHARED_FEATURE_SCHEMA)
        self.assertEqual(reversed_.threat_ids, (1015,))
        multiple = extract_features(position([(0, 1, 3), (1, 0, 4), (1, 1, -2)]), SHARED_FEATURE_SCHEMA)
        self.assertEqual(multiple.threat_ids, (1089, 1097))

    def test_shared_dense_padding_checkpoint_and_standard_library_export(self):
        torch.set_num_threads(1)
        row = position([(0, 1, 1), (1, 1, -8)])
        feature = extract_features(row, SHARED_FEATURE_SCHEMA)
        batch = feature_batch([feature])
        self.assertEqual(tuple(batch[0].shape), (1, 80))
        dense = torch.zeros(1, 1136)
        dense[0, 7] = dense[0, 953] = dense[0, 1079] = 1
        model = SparseNetwork(4, SHARED_FEATURE_SCHEMA)
        with torch.no_grad():
            expected = model.output((dense @ model.pieces.weight + model.context(batch[2]) + model.hidden_bias).clamp(0, 1))
            self.assertTrue(torch.allclose(model(*batch), expected, atol=1e-7))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_checkpoint(root / "checkpoint.pt", model, torch.optim.Adam(model.parameters()),
                            {"hidden": 4}, 0, torch.Generator(), "fixture")
            restored, _ = load_checkpoint(root / "checkpoint.pt")
            self.assertTrue(torch.equal(model(*batch), restored(*batch)))
            export_model(root / "model.json", restored, {})
            cpu = CPUModel.load(root / "model.json")
            self.assertLess(max(abs(a-b) for a,b in zip(cpu.predict(row), model(*batch).softmax(1)[0].tolist())), 1e-6)
            bad = json.loads((root / "model.json").read_text())
            bad["feature_schema"] = "jungle-f2-potential-capture-context-v1"
            with self.assertRaises(ValueError):
                CPUModel(bad)

if __name__ == "__main__":
    unittest.main()
