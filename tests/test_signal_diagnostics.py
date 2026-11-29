"""Three independent risks: legacy parity, gain placement, observer effects."""
import unittest

import torch

from jungle_nnue.pikafish_model import PikaNetwork, adapted_batch
from jungle_nnue.signal_diagnostics import SignalNetwork, probe, state_digest
from jungle_nnue.signal_training import fit, select
from jungle_nnue.training import equal_group_weights
from test_pikafish_adaptation import specification
from test_pikafish_protocol import record


class SignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_gain_one_exact_legacy_logits_and_all_parameter_gradients(self):
        rows = [record("a", 7), record("b", 50, -7, 1)]
        for architecture, heads in (("single", 1), ("pika_tail", 1), ("pika_tail", 16)):
            spec = specification(architecture=architecture, heads=heads)
            inputs = adapted_batch(rows, spec)
            torch.manual_seed(9)
            old = PikaNetwork(spec)
            torch.manual_seed(9)
            new = SignalNetwork(spec)
            self.assertEqual(state_digest(old), state_digest(new))
            self.assertTrue(torch.equal(old(*inputs), new(*inputs)))
            old(*inputs).square().sum().backward()
            new(*inputs).square().sum().backward()
            for a, b in zip(old.parameters(), new.parameters()):
                self.assertTrue(torch.equal(a.grad, b.grad))

    def test_gain_changes_only_product_and_mask_keeps_context_and_head(self):
        spec = specification(architecture="pika_tail", heads=16)
        model = SignalNetwork(spec, 80)
        with torch.no_grad():
            model.pieces.weight.fill_(1)
            model.context.weight.fill_(.1)
        ids = torch.tensor([[[0], [1]]])
        mask = torch.ones_like(ids, dtype=torch.float32)
        context = torch.ones((1, 17))
        heads = torch.tensor([7])
        logits, _, board, globals_value = model.signals(ids, mask, context, heads)
        self.assertTrue(torch.equal(board, torch.full_like(board, 20)))
        self.assertTrue(torch.allclose(globals_value, torch.full_like(globals_value, 1.7)))
        self.assertTrue(torch.equal(logits, model.tail(board + globals_value, heads)))
        masked = model(ids, mask * 0, context, heads)
        self.assertTrue(torch.equal(masked, model.tail(globals_value, heads)))

    def test_observation_preserves_grad_rng_and_training_with_partial_batches(self):
        rows = [record("a" if i < 4 else "b", 7 + i, target=i % 3) for i in range(7)]
        spec = specification(architecture="pika_tail")
        inputs = adapted_batch(rows, spec)
        data = (inputs, torch.tensor([r["target_wld"] for r in rows], dtype=torch.float32), torch.ones(7))
        groups = [r["group_id"] for r in rows]
        settings = {"learning_rate": .003, "checkpoints": [0, 1, 2, 3, 4, 5], "batch_size": 4}
        torch.manual_seed(12)
        plain = SignalNetwork(spec)
        torch.manual_seed(12)
        observed = SignalNetwork(spec)
        seen = []
        def observe(step, update):
            before = [None if p.grad is None else p.grad.clone() for p in observed.parameters()]
            rng = torch.get_rng_state().clone()
            probe(observed, inputs, data[1], equal_group_weights(data[2], groups))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for p, g in zip(observed.parameters(), before):
                self.assertTrue(p.grad is None if g is None else torch.equal(p.grad, g))
            seen.append((step, None if update is None else update["batch_rows"]))
        first = fit(plain, data, groups, settings, 12, lambda *args: None)
        second = fit(observed, data, groups, settings, 12, observe)
        self.assertEqual(first, second)
        self.assertEqual(state_digest(plain), state_digest(observed))
        self.assertEqual(seen, [(0, None), (1, 4), (2, 3), (3, 4), (4, 3), (5, 4)])
        history = [{"step": s, "metrics": {"dev": {"equal_group_cross_entropy": v}}}
                   for s, v in ((0, 1.1), (1, 1.), (2, 1.), (4, 1.05))]
        self.assertEqual(select(history), 1)
        self.assertEqual(select(history, [0, 4]), 4)


if __name__ == "__main__":
    unittest.main()
