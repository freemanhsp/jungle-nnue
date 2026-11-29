"""Material sharing and position residuals with matched initial functions."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import FEATURE_SCHEMA
from .supervision_training import StudyNetwork, numpy_probabilities as study_numpy

CHECKPOINT_SCHEMA = 'jungle-piece-sharing-checkpoint-v1'


class PieceSharingNetwork(nn.Module):
    def __init__(self, spec):
        super().__init__()
        mode = spec['input']
        if spec['schema'] != FEATURE_SCHEMA or mode not in (
                'presence', 'presence_board', 'tied_init', 'factorized'):
            raise ValueError('unsupported piece-sharing specification')
        self.spec = dict(spec)
        # Exactly the old presence initialization, including RNG consumption.
        base = StudyNetwork({**spec, 'input': 'presence'})
        self.core = base.core
        if mode == 'presence_board':
            self.core.context.weight.requires_grad_(False)
        elif mode == 'tied_init':
            # Equal at initialization only: every square is free to diverge.
            table = self.core.pieces.weight.detach().repeat_interleave(63, dim=0)
            self.core.pieces = nn.Embedding.from_pretrained(table, freeze=False)
        elif mode == 'factorized':
            self.residual = nn.Parameter(torch.zeros(1008, spec['hidden']))

    def forward(self, ids, mask, context):
        mode = self.spec['input']
        if mode == 'presence_board':
            context = torch.zeros_like(context)
        if mode == 'tied_init':
            return self.core(ids, mask, context)
        if mode != 'factorized':
            return self.core(ids // 63, mask, context)
        shared = (self.core.pieces(ids // 63) * mask.unsqueeze(-1)).sum(dim=1)
        positional = (F.embedding(ids, self.residual) * mask.unsqueeze(-1)).sum(dim=1)
        hidden = shared + positional + self.core.context(context) + self.core.hidden_bias
        return self.core.output(hidden.clamp(0, 1))


def make_model(spec):
    if spec['input'] == 'full' and spec['schema'] == FEATURE_SCHEMA:
        return StudyNetwork(spec)
    return PieceSharingNetwork(spec)


def numpy_probabilities(model, inputs, batch_size=512):
    """Independent float64 inference after folding sharing into an F1 table."""
    if model.spec['input'] == 'full':
        return study_numpy(model, inputs, batch_size)
    state = {k: v.detach().numpy().astype(np.float64) for k, v in model.state_dict().items()}
    table = state['core.pieces.weight']
    if model.spec['input'] != 'tied_init':
        table = np.repeat(table, 63, axis=0)
    if model.spec['input'] == 'factorized':
        table = table + state['residual']
    result = []
    for start in range(0, len(inputs[0]), batch_size):
        ids, mask, context = [v[start:start + batch_size].numpy().copy() for v in inputs]
        if model.spec['input'] == 'presence_board':
            context[:] = 0
        hidden = (table[ids] * mask[..., None]).sum(axis=1)
        hidden += context @ state['core.context.weight'].T + state['core.hidden_bias']
        logits = np.clip(hidden, 0, 1) @ state['core.output.weight'].T + state['core.output.bias']
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        result.append(p / p.sum(axis=1, keepdims=True))
    return np.concatenate(result)
