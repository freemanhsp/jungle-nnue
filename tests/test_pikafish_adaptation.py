"""Independent semantic cases and one model/export/continuation integration."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from jungle_nnue.accumulators import flip_board
from jungle_nnue.features import FEATURE_SCHEMA, SHARED_FEATURE_SCHEMA, extract_features
from jungle_nnue.model import SparseNetwork, feature_batch
from jungle_nnue.pikafish_features import (board_indices, covers_friend, extract_adapted,
    feature_dimensions, material_bucket, reflect_board, relation_tables)
from jungle_nnue.pikafish_inference import MODEL_SCHEMA, PikaCPU, paired_activation
from jungle_nnue.pikafish_model import PikaNetwork, adapted_batch, load_model, parameter_count, save_model
from test_capture_features import position


def specification(relations="none", buckets=False, mirror=False, architecture="single", heads=1):
    return {"features": {"relations": relations, "position_buckets": buckets, "mirror": mirror},
            "architecture": architecture, "hidden": 4, "tail": 16, "heads": heads}


class AdaptationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_complete_relation_binds_both_locations_and_preserves_shared_reference(self):
        a = position([(0, 1, 1), (1, 1, -8)])
        b = position([(5, 6, 1), (6, 6, -8)])
        spec = specification("enemy")["features"]
        table = relation_tables()[0]
        first = board_indices(a["board"], spec)
        second = board_indices(b["board"], spec)
        self.assertEqual(table[first[-1] - 1008], (1, 7, 8, -8))
        self.assertEqual(table[second[-1] - 1008], (1, 47, 48, -8))
        self.assertNotEqual(first[-1], second[-1])
        shared = specification("shared")["features"]
        self.assertEqual(board_indices(a["board"], shared), extract_features(a, SHARED_FEATURE_SCHEMA).active_ids)
        self.assertEqual(board_indices(b["board"], shared), extract_features(b, SHARED_FEATURE_SCHEMA).active_ids)

    def test_friendly_relation_is_geometry_and_rat_unblocks_remote_lion(self):
        board = position([(0, 4, 7), (3, 4, 3), (1, 4, 1)])["board"]
        self.assertFalse(covers_friend(board, 28, 31))
        cleared = list(board)
        cleared[29], cleared[36] = 0, 1
        self.assertTrue(covers_friend(cleared, 28, 31))
        ids = board_indices(cleared, specification("both")["features"])
        enemy, friend, _, _ = relation_tables()
        self.assertIn((7, 28, 31, 3), [friend[i - 1008 - len(enemy)] for i in ids if i >= 1008 + len(enemy)])
        # Friendly rank is ignored, so a lower animal can geometrically cover a higher one.
        self.assertTrue(covers_friend(position([(0, 1, 2), (1, 1, 8)])["board"], 7, 8))
        self.assertFalse(covers_friend(position([(1, 3, 1), (0, 3, 2)])["board"], 22, 21))

    def test_material_position_bucket_and_independent_mirror_views(self):
        row = position([(0, 1, 1), (0, 2, 7), (1, 2, -3)])
        row["common_globals"][0] = 0.75
        self.assertEqual(material_bucket(row["board"]), 3)
        self.assertEqual(material_bucket(flip_board(row["board"])), 0)
        stage = extract_adapted(row, specification(buckets=True)["features"], 2, 16)
        self.assertIn(3024 + 7, stage.views[0])
        self.assertEqual(stage.head, 12)
        reflected = {**row, "board": reflect_board(row["board"])}
        spec = specification("both", True, True)["features"]
        first, second = extract_adapted(row, spec, 2, 16), extract_adapted(reflected, spec, 2, 16)
        self.assertEqual(first, second)
        self.assertEqual(first.context[0], 0.75)
        self.assertLess(max(i for v in first.views for i in v), feature_dimensions(spec))

    def test_original_baseline_is_same_network_and_real_id_zero_is_masked(self):
        row = position([(0, 0, 1), (6, 8, -8)])
        spec = specification()
        torch.manual_seed(1729)
        old = SparseNetwork(4, FEATURE_SCHEMA)
        torch.manual_seed(1729)
        new = PikaNetwork(spec)
        for name, weights in old.state_dict().items():
            self.assertTrue(torch.equal(weights, new.state_dict()[name]), name)
        reference = old(*feature_batch([extract_features(row)]))
        self.assertTrue(torch.equal(reference, new(*adapted_batch([row], spec))))

    def test_product_signed_square_and_material_skip_are_hand_computed(self):
        row = position([])
        spec = specification(architecture="dual_product")
        model = PikaNetwork(spec)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.hidden_bias.copy_(torch.tensor([1., 2., 2., 1.]))
            model.output.weight[0, 0] = 1
        # Each perspective produces [1*2/4, 2*1/4] = [.5,.5].
        self.assertEqual(model(*adapted_batch([row], spec))[0].tolist(), [.5, 0., 0.])
        self.assertEqual(paired_activation([-1., 1., 4.], 2), [.25, .25, 1., 0., .5, 1.])
        spec = specification(architecture="pika_tail", heads=16)
        model = PikaNetwork(spec)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.tail.fc0_bias[0, -2] = 0.5
            model.tail.fc0_bias[12, -2] = 1.0
        self.assertEqual(model(*adapted_batch([row], spec))[0].tolist(), [.5, -.5, 0.])
        material = position([(0, 1, 1), (0, 2, 7)])
        self.assertEqual(model(*adapted_batch([material], spec))[0].tolist(), [1., -1., 0.])

    def test_export_checkpoint_continue_and_cpu_without_site_packages(self):
        rows = [position([(0, 1, 1), (1, 1, -8)]), position([(0, 4, 7), (3, 4, -3)]), position([])]
        spec = specification("both", True, True, "pika_tail", 16)
        torch.manual_seed(1731)
        model = PikaNetwork(spec)
        batch = adapted_batch(rows, spec)
        optimizer = torch.optim.Adam(model.parameters(), lr=.003)
        target = torch.tensor([[1., 0, 0], [0, 1., 0], [0, 0, 1.]])
        def step(network, opt):
            opt.zero_grad(set_to_none=True)
            loss = -(target * network(*batch).log_softmax(1)).sum(1).mean()
            loss.backward()
            opt.step()
        step(model, optimizer)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            save_model(folder / "checkpoint.pt", model, {"optimizer": optimizer.state_dict()})
            restored, saved = load_model(folder / "checkpoint.pt")
            resumed = torch.optim.Adam(restored.parameters(), lr=.003)
            resumed.load_state_dict(saved["optimizer"])
            step(model, optimizer)
            step(restored, resumed)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[name]), name)
            document = {"schema": MODEL_SCHEMA, "classes": ["win", "loss", "draw"], "spec": spec,
                        "weights": {k: v.detach().tolist() for k, v in model.state_dict().items()}}
            cpu = PikaCPU(document)
            expected = model(*batch).softmax(1).tolist()
            for row, values in zip(rows, expected):
                self.assertLess(max(abs(a-b) for a,b in zip(cpu.predict(row), values)), 1e-6)
            self.assertEqual(sum(p.numel() for p in model.parameters()), parameter_count(spec))
            (folder / "model.json").write_text(json.dumps(document))
            (folder / "rows.json").write_text(json.dumps(rows))
            code = "from pathlib import Path; import json; from jungle_nnue.pikafish_inference import PikaCPU; m=PikaCPU.load(Path('model.json')); print(json.dumps([m.predict(r) for r in json.loads(Path('rows.json').read_text())]))"
            process = subprocess.run([sys.executable, "-B", "-S", "-c", "import sys; sys.path.insert(0," + repr(str(Path(__file__).resolve().parents[1]/"src")) + "); " + code], cwd=folder, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(json.loads(process.stdout), [list(cpu.predict(r)) for r in rows])
            bad = {**document, "classes": ["loss", "win", "draw"]}
            with self.assertRaises(ValueError):
                PikaCPU(bad)


if __name__ == "__main__":
    unittest.main()
