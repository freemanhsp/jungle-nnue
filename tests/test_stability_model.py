"""New head mapping/sharing risks and one continuation/export integration."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import torch

from jungle_nnue.pikafish_model import PikaNetwork, adapted_batch
from jungle_nnue.stability_spec import EXPORT_SCHEMA, head_map, legacy_spec, parameter_count
from jungle_nnue.stability_model import StabilityNetwork, feature_batch, load_checkpoint, save_checkpoint
from jungle_nnue.stability_inference import StabilityCPU
from test_capture_features import position


def spec(layout="single", mode="independent"):
    return {"features": {"relations": "none", "position_buckets": False, "mirror": False},
            "hidden": 4, "tail": 16, "head_layout": layout, "head_mode": mode}


class StabilityModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_four_heads_ignore_rat_presence_and_legacy_functions_are_exact(self):
        self.assertEqual(head_map("jump_pair"), (0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3))
        rows = [position([]), position([(0, 0, 1), (0, 2, 7), (6, 6, -6)])]
        for layout, heads in (("single", 1), ("rat_jump_pair", 16)):
            s = spec(layout)
            torch.manual_seed(1729)
            old = PikaNetwork(legacy_spec(s, heads))
            torch.manual_seed(1729)
            new = StabilityNetwork(s)
            self.assertEqual(old.state_dict().keys(), new.state_dict().keys())
            self.assertTrue(all(torch.equal(w, new.state_dict()[k]) for k, w in old.state_dict().items()))
            self.assertTrue(torch.equal(old(*adapted_batch(rows, legacy_spec(s, heads))), new(*feature_batch(rows, s))))

    def test_shared_tail_starts_as_single_and_correction_changes_only_selected_head(self):
        rows = [position([]), position([(0, 1, 1), (0, 2, 7)])]
        shared_spec = spec("rat_jump_pair", "shared_residual")
        torch.manual_seed(1730)
        shared = StabilityNetwork(shared_spec)
        torch.manual_seed(1730)
        single = StabilityNetwork(spec())
        reference = single(*feature_batch(rows, spec())).detach()
        self.assertTrue(torch.equal(reference, shared(*feature_batch(rows, shared_spec))))
        with torch.no_grad():
            shared.correction_bias[12, 0] = .5
        actual = shared(*feature_batch(rows, shared_spec))
        self.assertTrue(torch.equal(actual[0], reference[0]))
        self.assertAlmostEqual(float(actual[1, 0] - reference[1, 0]), .5, places=6)
        self.assertTrue(torch.equal(actual[1, 1:], reference[1, 1:]))
        actual.sum().backward()
        self.assertTrue(torch.any(shared.tail.fc2_weight.grad != 0))
        self.assertEqual(shared.correction_bias.grad.sum(1).nonzero().flatten().tolist(), [0, 12])

    def test_four_and_shared_heads_continue_and_export_without_training_imports(self):
        rows = [position([]), position([(0, 1, 1), (0, 2, 7)]), position([(6, 6, -6)])]
        targets = torch.eye(3)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for s in (spec("jump_pair"), spec("rat_jump_pair", "shared_residual")):
                torch.manual_seed(1731)
                model = StabilityNetwork(s)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.1)
                inputs = feature_batch(rows, s)
                def step(m, opt):
                    opt.zero_grad(set_to_none=True)
                    loss = -((targets * .9 + .1 / 3) * m(*inputs).log_softmax(1)).sum(1).mean()
                    loss.backward()
                    opt.step()
                step(model, optimizer)
                save_checkpoint(folder / "checkpoint.pt", model, {"optimizer": optimizer.state_dict()})
                restored, saved = load_checkpoint(folder / "checkpoint.pt")
                resumed = torch.optim.AdamW(restored.parameters(), lr=.003, weight_decay=.1)
                resumed.load_state_dict(saved["optimizer"])
                step(model, optimizer)
                step(restored, resumed)
                self.assertTrue(all(torch.equal(w, restored.state_dict()[k]) for k, w in model.state_dict().items()))
                document = {"schema": EXPORT_SCHEMA, "spec": s, "classes": ["win", "loss", "draw"],
                            "weights": {k: w.detach().tolist() for k, w in model.state_dict().items()}}
                cpu = StabilityCPU(document)
                expected = model(*inputs).softmax(1).tolist()
                for row, probabilities in zip(rows, expected):
                    self.assertLess(max(abs(a - b) for a, b in zip(cpu.predict(row), probabilities)), 1e-6)
                self.assertEqual(parameter_count(s), sum(p.numel() for p in model.parameters()))
            (folder / "model.json").write_text(json.dumps(document))
            (folder / "rows.json").write_text(json.dumps(rows))
            code = "from pathlib import Path; import json; from jungle_nnue.stability_inference import StabilityCPU; c=StabilityCPU.load(Path('model.json')); print(json.dumps([c.predict(r) for r in json.loads(Path('rows.json').read_text())]))"
            process = subprocess.run([sys.executable, "-B", "-S", "-c", "import sys; sys.path.insert(0," + repr(str(Path(__file__).resolve().parents[1] / 'src')) + "); " + code], cwd=folder, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(json.loads(process.stdout), [list(cpu.predict(row)) for row in rows])
            with self.assertRaisesRegex(ValueError, "unsupported"):
                StabilityCPU({**document, "classes": ["loss", "win", "draw"]})


if __name__ == "__main__":
    unittest.main()
