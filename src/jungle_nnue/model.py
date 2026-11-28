"""Small float32 sparse F1 network and safe checkpoint restoration."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .features import COMMON_GLOBALS, FEATURE_SCHEMA, MAX_ACTIVE, PIECE_FEATURES, Features

CHECKPOINT_SCHEMA = "jungle-f1-checkpoint-v1"


def feature_batch(features: list[Features]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = torch.zeros((len(features), MAX_ACTIVE), dtype=torch.long)
    mask = torch.zeros((len(features), MAX_ACTIVE), dtype=torch.float32)
    for row, feature in enumerate(features):
        count = len(feature.piece_ids)
        ids[row, :count] = torch.tensor(feature.piece_ids, dtype=torch.long)
        mask[row, :count] = 1
    context = torch.tensor([f.common_globals for f in features], dtype=torch.float32)
    return ids, mask, context


class F1Network(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        if type(hidden) is not int or hidden <= 0:
            raise ValueError("hidden width must be a positive integer")
        self.hidden = hidden
        self.pieces = nn.Embedding(PIECE_FEATURES, hidden)
        self.context = nn.Linear(COMMON_GLOBALS, hidden, bias=False)
        self.hidden_bias = nn.Parameter(torch.zeros(hidden))
        self.output = nn.Linear(hidden, 3)
        nn.init.normal_(self.pieces.weight, mean=0, std=0.02)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # ID 0 is a real rat-square feature: padding must use an explicit mask.
        summed = (self.pieces(ids) * mask.unsqueeze(-1)).sum(dim=1)
        activated = (summed + self.context(context) + self.hidden_bias).clamp(0, 1)
        return self.output(activated)


def load_checkpoint(path: Path) -> tuple[F1Network, dict]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema") != CHECKPOINT_SCHEMA or state.get("feature_schema") != FEATURE_SCHEMA:
        raise ValueError("unsupported checkpoint/feature schema")
    model = F1Network(state["config"]["hidden"])
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, state
