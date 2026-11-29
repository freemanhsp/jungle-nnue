"""Small float32 adaptations of Pikafish's two views, product and material heads."""

import math
import torch
from torch import nn

from .pikafish_features import feature_dimensions, extract_adapted

MODEL_VERSION = "jungle-pikafish-float-v1"
ARCHITECTURES = ("single", "dual_clip", "dual_product", "pika_tail", "context_linear")


def validate_model(spec: dict):
    if set(spec) != {"features", "architecture", "hidden", "tail", "heads"}:
        raise ValueError("unexpected adapted model fields")
    feature_dimensions(spec["features"])
    if (spec["architecture"] not in ARCHITECTURES or type(spec["hidden"]) is not int
            or not 2 <= spec["hidden"] <= 4096 or spec["hidden"] % 2
            or spec["tail"] != 16 or spec["heads"] not in (1, 16)
            or spec["heads"] != 1 and spec["architecture"] != "pika_tail"):
        raise ValueError("unsupported adapted model architecture")


def transformed_width(spec: dict) -> int:
    return spec["hidden"] * (2 if spec["architecture"] == "dual_clip" else 1)


def parameter_count(spec: dict) -> int:
    validate_model(spec)
    if spec["architecture"] == "context_linear":
        return 54
    h, t, d = spec["hidden"], spec["tail"], feature_dimensions(spec["features"])
    if spec["architecture"] == "pika_tail":
        return (d + 18) * h + spec["heads"] * (h * t + 2 * t * t + 14 * t + 3)
    return d * h + h + 20 * transformed_width(spec) + 3


def adapted_batch(rows: list[dict], spec: dict) -> tuple:
    validate_model(spec)
    views = 1 if spec["architecture"] == "single" else 2
    features = [extract_adapted(row, spec["features"], views, spec["heads"]) for row in rows]
    maximum = max(1, max(len(v) for f in features for v in f.views))
    ids = torch.zeros((len(rows), views, maximum), dtype=torch.long)
    mask = torch.zeros_like(ids, dtype=torch.float32)
    for i, feature in enumerate(features):
        for j, indices in enumerate(feature.views):
            ids[i, j, :len(indices)] = torch.tensor(indices, dtype=torch.long)
            mask[i, j, :len(indices)] = 1
    context = torch.tensor([f.context for f in features], dtype=torch.float32)
    heads = torch.tensor([f.head for f in features], dtype=torch.long)
    return ids, mask, context, heads


def activation_pair(value, scale: float):
    normalized = value / scale
    return torch.cat((normalized.square().clamp(0, 1), normalized.clamp(0, 1)), dim=1)


class MaterialTail(nn.Module):
    def __init__(self, inputs: int, width: int, heads: int):
        super().__init__()
        self.heads = heads
        for prefix, incoming, outgoing in (("fc0", inputs, width), ("fc1", 2 * width, width), ("fc2", 4 * width, 3)):
            weight = nn.Parameter(torch.empty(heads, outgoing, incoming))
            bias = nn.Parameter(torch.empty(heads, outgoing))
            nn.init.uniform_(weight, -1 / math.sqrt(incoming), 1 / math.sqrt(incoming))
            nn.init.uniform_(bias, -1 / math.sqrt(incoming), 1 / math.sqrt(incoming))
            setattr(self, prefix + "_weight", weight)
            setattr(self, prefix + "_bias", bias)

    def affine(self, prefix: str, value, heads):
        weight, bias = getattr(self, prefix + "_weight")[heads], getattr(self, prefix + "_bias")[heads]
        return torch.bmm(weight, value.unsqueeze(-1)).squeeze(-1) + bias

    def forward(self, value, heads):
        first = self.affine("fc0", value, heads)
        a = activation_pair(first, 2.0)
        b = activation_pair(self.affine("fc1", a, heads), 1.0)
        logits = self.affine("fc2", torch.cat((a, b), dim=1), heads)
        score = first[:, -2] - first[:, -1]
        return logits + torch.stack((score, -score, torch.zeros_like(score)), dim=1)


class PikaNetwork(nn.Module):
    def __init__(self, spec: dict):
        super().__init__()
        validate_model(spec)
        self.spec = spec
        h, width = spec["hidden"], transformed_width(spec)
        if spec["architecture"] == "context_linear":
            self.context = nn.Linear(17, 3)
            return
        self.pieces = nn.Embedding(feature_dimensions(spec["features"]), h)
        self.context = nn.Linear(17, width, bias=False)
        self.hidden_bias = nn.Parameter(torch.zeros(h))
        if spec["architecture"] == "pika_tail":
            self.tail = MaterialTail(width, spec["tail"], spec["heads"])
        else:
            self.output = nn.Linear(width, 3)
        nn.init.normal_(self.pieces.weight, mean=0, std=0.02)
        if sum(p.numel() for p in self.parameters()) != parameter_count(spec):
            raise ValueError("declared model capacity differs from actual parameters")

    def forward(self, ids, mask, context, heads):
        if self.spec["architecture"] == "context_linear":
            return self.context(context)
        accumulated = (self.pieces(ids) * mask.unsqueeze(-1)).sum(dim=2) + self.hidden_bias
        kind = self.spec["architecture"]
        if kind == "single":
            transformed = (accumulated[:, 0] + self.context(context)).clamp(0, 1)
        elif kind == "dual_clip":
            transformed = (accumulated.flatten(1) + self.context(context)).clamp(0, 1)
        else:
            clipped = accumulated.clamp(0, 2)
            half = self.spec["hidden"] // 2
            transformed = (clipped[:, :, :half] * clipped[:, :, half:] / 4).flatten(1)
            transformed = transformed + self.context(context)
        return self.tail(transformed, heads) if kind == "pika_tail" else self.output(transformed)


def save_model(path, model: PikaNetwork, extra: dict):
    torch.save({"schema": MODEL_VERSION, "spec": model.spec, "state": model.state_dict(), **extra}, path)


def load_model(path) -> tuple:
    document = torch.load(path, map_location="cpu", weights_only=True)
    if document["schema"] != MODEL_VERSION:
        raise ValueError("unsupported adapted checkpoint")
    model = PikaNetwork(document["spec"])
    model.load_state_dict(document["state"], strict=True)
    model.eval()
    return model, document
