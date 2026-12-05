"""Width reuse and mixed-domain tensor risks, using only synthetic states."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from jungle_nnue.capacity_restart_training import initialize, align_padding, check_reuse, ARCHITECTURES
from jungle_nnue.standard_training import initialize as old_initialize
from jungle_nnue.supervision_training import digest_state
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.rules import initial_position
from jungle_nnue.leaf_transfer_training import _tensors, probabilities, _export, _portable


class CapacityRestartTests(unittest.TestCase):
    def test_h64_exact_initial_state_and_h512_portable_forward(self):
        torch.set_num_threads(2)
        self.assertEqual(digest_state(initialize(ARCHITECTURES['F1-H64'], 1729)),
                         digest_state(old_initialize('f1-h64', 1729)))
        row = {**observation(initial_position()), 'target_wld': [0., 0., 1.], 'weight': 1.}
        spec = ARCHITECTURES['F1-H512']; model = initialize(spec, 1729)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 526851)
        data = _tensors([row], spec)[0]
        a = probabilities(model, data, spec)
        b = probabilities(model, data, spec, independent=True)
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.json'
            _export(path, model, spec, {'test': True})
            np.testing.assert_allclose(_portable(path, spec, {'test': True}).predict(row), b[0], atol=1e-10, rtol=0)

    def test_padding_preserves_logits_and_gradients_in_mixed_batch(self):
        for name in ('F1-H512', 'PT-H128'):
            spec = ARCHITECTURES[name]; model = initialize(spec, 7)
            def data(n):
                shape = (1, 2, n) if spec['kind'] == 'transfer' else (1, n)
                ids = torch.arange(int(np.prod(shape))).reshape(shape)
                return ((ids, torch.ones(shape), torch.zeros((1, 17))),
                        torch.tensor([[.2, .3, .5]]), torch.ones(1))
            domains = {'natural': data(2), 'restart': data(5)}
            expected = torch.cat([model(*v[0]) for v in domains.values()])
            aligned = align_padding(domains)
            inputs = tuple(torch.cat([v[0][i] for v in aligned.values()]) for i in range(3))
            actual = model(*inputs)
            torch.testing.assert_close(expected, actual, atol=1e-7, rtol=1e-6)
            g1 = torch.autograd.grad(expected.sum(), tuple(model.parameters()), retain_graph=True)
            g2 = torch.autograd.grad(actual.sum(), tuple(model.parameters()))
            for a, b in zip(g1, g2):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    def test_reuse_rejects_different_labels_or_training_schedule(self):
        old = {'inputs': {'dev': 'hash-a'}, 'seal_sha256': 'a', 'protection_sha256': 'b',
               'seeds': [1], 'checkpoints': [0, 1], 'conditions': {'N': None, 'R2': 'r2000', 'R10': 'r10000'}}
        cfg = copy.deepcopy(old); cfg['conditions'] = {'N': None, 'R10': 'r10000'}
        report = {'git_dirty': False, 'confirmation_opened': False, 'new_teacher_calls': 0}
        check_reuse(old, cfg, report)
        for key, value in [('inputs', {'dev': 'hash-b'}), ('checkpoints', [0, 2])]:
            changed = copy.deepcopy(cfg); changed[key] = value
            with self.assertRaisesRegex(ValueError, 'reuse contract'):
                check_reuse(old, changed, report)


if __name__ == '__main__':
    unittest.main()
