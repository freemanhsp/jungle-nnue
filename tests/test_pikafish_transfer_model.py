"""Independent signed-square/skip, initialization and portable-model contracts."""

import copy
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from jungle_nnue.pikafish_transfer.export import export_document, export_model
from jungle_nnue.pikafish_transfer.inference import (PortableEvaluator, TransferCPU,
                                                    numpy_logits, numpy_probabilities)
from jungle_nnue.pikafish_transfer.model import TransferNetwork, batch, parameter_count, tensors


def row():
    board = [0] * 63; board[0] = 1; board[14] = 2; board[15] = 8; board[20] = -3
    return {"schema": "jungle-observation-wld-v1", "board": board,
            "history": [[] for _ in range(14)],
            "rules": {"scoring": 0, "draw": "draw", "loop": "none"},
            "common_globals": [0.] * 17, "target_wld": [.2, .7, .1], "weight": 1.}


class TransferModelTests(unittest.TestCase):
    def test_matched_initialization_mask_id_zero_and_independent_inference(self):
        p_spec = {"hidden": 4, "relations": "none", "mirror": False}
        t_spec = {**p_spec, "relations": "both"}
        p, pt = TransferNetwork(p_spec, seed=1729), TransferNetwork(t_spec, seed=1729)
        self.assertTrue(torch.equal(p.pieces.weight, pt.pieces.weight[:1008]))
        self.assertTrue(torch.equal(pt.pieces.weight[1008:], torch.zeros_like(pt.pieces.weight[1008:])))
        for key, value in p.state_dict().items():
            if key != "pieces.weight": self.assertTrue(torch.equal(value, pt.state_dict()[key]))
        records = [row(), {**row(), "board": [0] * 63}]
        inputs = batch(records, p_spec)
        self.assertEqual(int(inputs[0][0, 0, 0]), 0)
        self.assertEqual(float(inputs[1][0, 0, 0]), 1.)
        self.assertTrue(torch.equal(p(*inputs), pt(*batch(records, t_spec))))
        with torch.no_grad():
            actual = pt(*batch(records, t_spec)).softmax(1).numpy()
        independent = numpy_probabilities(pt, batch(records, t_spec))
        np.testing.assert_allclose(actual, independent, atol=1e-6, rtol=0)
        document = export_document(pt, {"seed": 1729})
        cpu = TransferCPU(document)
        for r, expected in zip(records, independent):
            np.testing.assert_allclose(cpu.predict(r), expected, atol=1e-12, rtol=0)
        self.assertEqual(parameter_count(t_spec), sum(x.numel() for x in pt.parameters()))
        data = tensors([row()], t_spec)
        self.assertEqual(tuple(data[1].shape), (1, 3))
        # Zero-initialized relation rows must still receive gradients. No optimizer step.
        with torch.no_grad(): pt.hidden_bias.fill_(1.)
        loss = -(data[1] * pt(*data[0]).log_softmax(1)).sum()
        loss.backward()
        self.assertGreater(float(pt.pieces.weight.grad[1008:].abs().sum()), 0.)

    def test_signed_square_context_product_and_skip_have_independent_oracle(self):
        spec = {"hidden": 4, "relations": "none", "mirror": False}
        model = TransferNetwork(spec, seed=1)
        with torch.no_grad():
            for value in model.parameters(): value.zero_()
            model.hidden_bias.fill_(1.)
            model.fc0.weight[0, 4] = -2.  # context0=.5 gives z0[0]=-1
            model.fc0.weight[1, 0] = 4.  # product .25 gives z0[1]=1
            model.fc0.bias[30] = .25; model.fc0.bias[31] = -.5
            model.fc1.weight[0, 0] = 2.  # negative z0 squares to .25; z1=.5
            model.fc2.weight[0, 0] = 2.; model.fc2.weight[0, 64] = 2.
        record = row(); record["common_globals"][0] = .5
        inputs = batch([record], spec)
        expected = np.array([[1.75, -.75, 0.]])  # .5+.5+(z0[30]-z0[31])
        with torch.no_grad(): actual = model(*inputs).numpy()
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(numpy_logits(model, inputs), expected)
        cpu = TransferCPU(export_document(model, {"test": "explicit-oracle"}))
        np.testing.assert_array_equal([cpu.logits(record)], expected)
        values = [math.exp(x - 1.75) for x in expected[0]]
        np.testing.assert_allclose(cpu.predict(record), np.asarray(values) / sum(values), atol=1e-15)
        with torch.no_grad():
            model.hidden_bias.fill_(3.)  # Must saturate at 255/128, before product.
            model.fc0.weight[30, 0] = 1.
        clipped_product = (255. / 128.)**2 / 4.
        saturated = np.array([[1.75 + clipped_product, -.75 - clipped_product, 0.]])
        with torch.no_grad(): actual = model(*inputs).numpy()
        np.testing.assert_array_equal(actual, saturated)
        np.testing.assert_array_equal(numpy_logits(model, inputs), saturated)
        np.testing.assert_array_equal([TransferCPU(export_document(model, {})).logits(record)], saturated)

    def test_portable_contract_hash_and_nonfinite_rejections(self):
        model = TransferNetwork({"hidden": 4, "relations": "none", "mirror": True}, seed=1)
        document = export_document(model, {"seed": 1})
        for key, value in (("vocabulary_sha256", "wrong"), ("classes", ["win", "draw", "loss"]),
                           ("dimensions", 0)):
            bad = copy.deepcopy(document); bad[key] = value
            with self.assertRaises(ValueError): TransferCPU(bad)
        bad = copy.deepcopy(document); bad["weights"]["fc0.bias"][0] = float("nan")
        with self.assertRaises(ValueError): TransferCPU(bad)
        bad = copy.deepcopy(document); bad["weights"]["fc2.bias"].pop()
        with self.assertRaises(ValueError): TransferCPU(bad)
        with self.assertRaises(ValueError): PortableEvaluator(document, {"seed": 2})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "portable.json"
            saved = export_model(path, model, {"seed": 1})
            PortableEvaluator.load(path, saved["sha256"], {"seed": 1})
            with self.assertRaises(ValueError): TransferCPU.load(path, "0" * 64)
            with self.assertRaises(FileExistsError): export_model(path, model, {"seed": 1})


if __name__ == "__main__":
    unittest.main()
