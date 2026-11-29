"""Small widths, coarser heads, or shared tail plus zero-initialized corrections."""
import torch
from torch import nn
from .pikafish_features import feature_dimensions
from .pikafish_model import MaterialTail, adapted_batch
from .stability_spec import CHECKPOINT_SCHEMA, LAYOUTS, head_map, legacy_spec, parameter_count, validate_spec


def feature_batch(rows, spec):
    # Preserve the full 16-state head ID for model mapping and diagnostics.
    return adapted_batch(rows, legacy_spec(spec))


class StabilityNetwork(nn.Module):
    def __init__(self, spec):
        super().__init__()
        validate_spec(spec)
        self.spec = spec
        h, n = spec["hidden"], LAYOUTS[spec["head_layout"]]
        self.pieces = nn.Embedding(feature_dimensions(spec["features"]), h)
        self.context = nn.Linear(17, h, bias=False)
        self.hidden_bias = nn.Parameter(torch.zeros(h))
        self.tail = MaterialTail(h, 16, n if spec["head_mode"] == "independent" else 1)
        if spec["head_mode"] == "shared_residual":
            self.correction_weight = nn.Parameter(torch.zeros(n, 3, h))
            self.correction_bias = nn.Parameter(torch.zeros(n, 3))
        nn.init.normal_(self.pieces.weight, mean=0, std=0.02)
        self.register_buffer("head_lookup", torch.tensor(head_map(spec["head_layout"]), dtype=torch.long), persistent=False)
        if sum(p.numel() for p in self.parameters()) != parameter_count(spec):
            raise ValueError("actual stability capacity differs")

    def forward(self, ids, mask, context, full_heads):
        raw = (self.pieces(ids) * mask.unsqueeze(-1)).sum(2) + self.hidden_bias
        clipped = raw.clamp(0, 2)
        half = self.spec["hidden"] // 2
        value = (clipped[:, :, :half] * clipped[:, :, half:] / 4).flatten(1) + self.context(context)
        selected = self.head_lookup[full_heads]
        if self.spec["head_mode"] == "independent":
            return self.tail(value, selected)
        shared = self.tail(value, torch.zeros_like(selected))
        correction = torch.bmm(self.correction_weight[selected], value.unsqueeze(-1)).squeeze(-1) + self.correction_bias[selected]
        return shared + correction


def save_checkpoint(path, model, metadata):
    torch.save({"schema": CHECKPOINT_SCHEMA, "spec": model.spec, "state": model.state_dict(), **metadata}, path)


def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["schema"] != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported stability checkpoint")
    model = StabilityNetwork(saved["spec"])
    model.load_state_dict(saved["state"], strict=True)
    model.eval()
    return model, saved
