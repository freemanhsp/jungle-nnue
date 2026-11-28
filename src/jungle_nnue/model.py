"""Small float32 sparse F1 network and safe checkpoint restoration."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .features import COMMON_GLOBALS, FEATURE_LAYOUTS, FEATURE_SCHEMA, Features

CHECKPOINT_SCHEMA = "jungle-f1-checkpoint-v1"


def feature_batch(features: list[Features]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not features or len({feature.schema for feature in features}) != 1:
        raise ValueError("batch must contain one supported feature schema")
    _, maximum = FEATURE_LAYOUTS[features[0].schema]
    ids = torch.zeros((len(features), maximum), dtype=torch.long)
    mask = torch.zeros((len(features), maximum), dtype=torch.float32)
    for row, feature in enumerate(features):
        count = len(feature.active_ids)
        if count > maximum:
            raise ValueError("active feature count exceeds schema bound")
        ids[row, :count] = torch.tensor(feature.active_ids, dtype=torch.long)
        mask[row, :count] = 1
    context = torch.tensor([f.common_globals for f in features], dtype=torch.float32)
    return ids, mask, context


class SparseNetwork(nn.Module):
    def __init__(self, hidden: int = 64, feature_schema: str = FEATURE_SCHEMA):
        super().__init__()
        if type(hidden) is not int or hidden <= 0:
            raise ValueError("hidden width must be a positive integer")
        self.hidden = hidden
        if feature_schema not in FEATURE_LAYOUTS:
            raise ValueError("unsupported network feature schema")
        self.feature_schema = feature_schema
        count, _ = FEATURE_LAYOUTS[feature_schema]
        self.pieces = nn.Embedding(count, hidden)
        self.context = nn.Linear(COMMON_GLOBALS, hidden, bias=False)
        self.hidden_bias = nn.Parameter(torch.zeros(hidden))
        self.output = nn.Linear(hidden, 3)
        nn.init.normal_(self.pieces.weight, mean=0, std=0.02)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # ID 0 is a real rat-square feature: padding must use an explicit mask.
        summed = (self.pieces(ids) * mask.unsqueeze(-1)).sum(dim=1)
        activated = (summed + self.context(context) + self.hidden_bias).clamp(0, 1)
        return self.output(activated)


F1Network = SparseNetwork  # Preserve the initial F1 import and default architecture.


def load_checkpoint(path: Path) -> tuple[SparseNetwork, dict]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema") != CHECKPOINT_SCHEMA or state.get("feature_schema") not in FEATURE_LAYOUTS:
        raise ValueError("unsupported checkpoint/feature schema")
    model = SparseNetwork(state["config"]["hidden"], state["feature_schema"])
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, state
