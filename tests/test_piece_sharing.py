"""Sharing semantics, matched initialization, and selected-state restoration."""

from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import torch

from jungle_nnue.features import FEATURE_SCHEMA
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.research import write_split
from jungle_nnue.piece_sharing import CHECKPOINT_SCHEMA, make_model, numpy_probabilities
from jungle_nnue.piece_sharing_study import load_development
from jungle_nnue.supervision_training import train_trial
from test_supervision_data import row


def spec(mode, hidden=2):
    return {'input': mode, 'hidden': hidden, 'schema': FEATURE_SCHEMA}


class PieceSharingTests(unittest.TestCase):
    def test_hand_calculated_presence_position_and_mask(self):
        # Rat on 0, opponent elephant on 62; padded zero must add nothing.
        inputs = (torch.tensor([[0, 1007, 0]]), torch.tensor([[1., 1., 0.]]), torch.zeros(1, 17))
        inputs[2][0, 0] = .5
        for mode, h in [('presence', .75), ('presence_board', .6), ('tied_init', .75), ('factorized', .85)]:
            model = make_model(spec(mode))
            with torch.no_grad():
                for p in model.parameters():
                    p.zero_()
                model.core.pieces.weight[0, 0] = .2
                model.core.pieces.weight[1007 if mode == 'tied_init' else 15, 0] = .4
                model.core.context.weight[0, 0] = .3
                model.core.output.weight[0, 0] = 1
                model.core.output.weight[1, 0] = -1
                if mode == 'factorized':
                    model.residual[0, 0] = .1
            expected = torch.tensor([[h, -h, 0.]]).softmax(1).numpy()
            np.testing.assert_allclose(model(*inputs).softmax(1).detach().numpy(), expected, atol=1e-7)
            np.testing.assert_allclose(numpy_probabilities(model, inputs), expected, atol=1e-7)
            if mode == 'presence_board':
                self.assertFalse(model.core.context.weight.requires_grad)

    def test_identical_initial_function_but_different_unseen_square_update(self):
        models = {}
        for mode in ('presence', 'tied_init', 'factorized'):
            torch.manual_seed(7)
            models[mode] = make_model(spec(mode, 8))
        inputs = (torch.tensor([[0, 1007], [63, 504]]), torch.ones(2, 2), torch.zeros(2, 17))
        initial = models['presence'](*inputs)
        for model in models.values():
            self.assertTrue(torch.equal(model(*inputs), initial))
        for mode, model in models.items():
            # An update through rat-square 0 should affect square 1 only when shared.
            with torch.no_grad():
                for p in model.parameters():
                    p.zero_()
                model.core.hidden_bias.fill_(.2)
                model.core.output.weight[0].fill_(1)
            unseen = (torch.tensor([[1]]), torch.ones(1, 1), torch.zeros(1, 17))
            before = model(*unseen).detach().clone()
            model(torch.tensor([[0]]), torch.ones(1, 1), torch.zeros(1, 17))[0, 0].backward()
            with torch.no_grad():
                # Update embeddings only, so a global bias cannot explain the change.
                model.core.pieces.weight.add_(model.core.pieces.weight.grad, alpha=-.01)
                if mode == 'factorized':
                    model.residual.add_(model.residual.grad, alpha=-.01)
            self.assertEqual(torch.equal(before, model(*unseen)), mode == 'tied_init')
            np.testing.assert_allclose(numpy_probabilities(model, unseen),
                                       model(*unseen).softmax(1).detach().numpy(), atol=1e-7)

    def test_factorized_selected_checkpoint_round_trip(self):
        torch.set_num_threads(1)
        rows = {'train': [row('a', 0), row('a', 1), row('b', 7, target=(0, 1, 0))],
                'dev': [row('c', 8), row('d', 9, target=(0, 0, 1))]}
        settings = {'learning_rate': .003, 'batch_size': 2, 'evaluation_batch_size': 2, 'checkpoints': [0, 1, 3]}
        with tempfile.TemporaryDirectory() as directory:
            result = train_trial(rows, spec('factorized', 4), 19, settings, Path(directory) / 'trial', {},
                                 model_factory=make_model, numpy_forward=numpy_probabilities,
                                 checkpoint_schema=CHECKPOINT_SCHEMA)
            self.assertEqual(result['restored_max_probability_error'], 0)
            self.assertLess(result['numpy_max_probability_error'], 1e-6)
            loaded = torch.load(Path(directory) / 'trial/selected.pt', weights_only=True)
            self.assertEqual(loaded['schema'], CHECKPOINT_SCHEMA)
            self.assertEqual(result['selected_step'], min(result['history'],
                key=lambda e: e['metrics']['dev']['equal_group_cross_entropy'])['step'])

    def test_load_boundary_and_manifest_rejection_without_test_file(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            splits = {s: write_split(folder / (s + '.jsonl'), [row(s, 0)])
                      for s in ('small', 'medium', 'dev')}
            splits['test'] = {'path': 'MUST-NOT-OPEN', 'sha256': 'invalid'}
            (folder / 'manifest.json').write_text(json.dumps({'splits': splits}))
            identity = sha256_file(folder / 'manifest.json')
            self.assertEqual(set(load_development(folder, identity)), {'small', 'medium', 'dev'})
            (folder / 'small.jsonl').write_text('changed')
            with self.assertRaises(ValueError):
                load_development(folder, identity)


if __name__ == '__main__':
    unittest.main()
