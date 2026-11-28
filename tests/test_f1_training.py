"""Distinct sparse/dense and checkpoint/export integration risks."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from jungle_nnue.features import extract_features
from jungle_nnue.inference import CPUModel
from jungle_nnue.model import F1Network, feature_batch, load_checkpoint
from jungle_nnue.training import export_model, save_checkpoint, weighted_loss
from test_features import observation

ROOT = Path(__file__).resolve().parents[1]


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sparse_equals_independent_dense_and_masks_real_id_zero(self):
        empty = observation()
        pieces = observation()
        pieces["board"][0] = 1
        pieces["board"][62] = -8
        pieces["common_globals"][4] = 0.25
        model = F1Network(4)
        batch = feature_batch([extract_features(row) for row in (empty, pieces)])
        dense = torch.zeros((2, 1008))
        dense[1, 0] = 1
        dense[1, 1007] = 1
        with torch.no_grad():
            model.pieces.weight[0].fill_(0.25)
            expected = model.output((dense @ model.pieces.weight + model.context(batch[2])
                                     + model.hidden_bias).clamp(0, 1))
            self.assertTrue(torch.allclose(model(*batch), expected, atol=1e-7))
            self.assertTrue(torch.allclose(model(*batch)[0], model.output.bias, atol=1e-7))

    def test_train_resume_export_and_no_site_packages_cpu_cli(self):
        torch.manual_seed(1729)
        rows = [observation(), observation()]
        rows[0]["board"][0] = 1
        rows[1]["board"][62] = -8
        inputs = feature_batch([extract_features(row) for row in rows])
        target = torch.tensor([[1., 0, 0], [0, 1., 0]])
        weight = torch.tensor([1., 0.5])
        model = F1Network(4)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
        shuffle = torch.Generator().manual_seed(1729)

        def step(network, opt, generator):
            order = torch.randperm(2, generator=generator)
            opt.zero_grad(set_to_none=True)
            loss = weighted_loss(network(*(x[order] for x in inputs)), target[order], weight[order])
            loss.backward()
            opt.step()

        original = model.pieces.weight.detach().clone()
        step(model, optimizer, shuffle)
        self.assertFalse(torch.equal(original, model.pieces.weight))
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            checkpoint = directory / "model.pt"
            save_checkpoint(checkpoint, model, optimizer, {"hidden": 4}, 1, shuffle, "test-dataset")
            restored, state = load_checkpoint(checkpoint)
            self.assertTrue(torch.equal(model(*inputs), restored(*inputs)))
            self.assertEqual(state["epoch"], 1)
            self.assertEqual(state["dataset_manifest_sha256"], "test-dataset")
            resumed_optimizer = torch.optim.Adam(restored.parameters(), lr=0.003)
            resumed_optimizer.load_state_dict(state["optimizer"])
            resumed_shuffle = torch.Generator()
            resumed_shuffle.set_state(state["shuffle_rng"])
            torch.set_rng_state(state["torch_rng"])
            step(model, optimizer, shuffle)
            step(restored, resumed_optimizer, resumed_shuffle)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[name]), name)
            export = directory / "model.json"
            export_model(export, restored, {"fixture": True})
            cpu = CPUModel.load(export)
            reference = restored(*inputs).softmax(dim=1).tolist()
            for row, expected in zip(rows, reference):
                self.assertLess(max(abs(a - b) for a, b in zip(cpu.predict(row), expected)), 1e-6)
            observations = directory / "input.jsonl"
            observations.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            # -S removes site-packages: this process cannot rely on Torch or NumPy.
            result = subprocess.run([sys.executable, "-S", str(ROOT / "scripts/predict_f1.py"),
                                     str(export), str(observations)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            predictions = [json.loads(line)["predicted_wld"] for line in result.stdout.splitlines()]
            self.assertEqual(predictions, [list(cpu.predict(row)) for row in rows])


if __name__ == "__main__":
    unittest.main()
