"""Standard-library inference for the independently implemented float adaptation."""

import json
import math
from pathlib import Path

from .pikafish_features import extract_adapted, feature_dimensions

MODEL_SCHEMA = "jungle-pikafish-float-json-v1"


def affine(matrix, bias, inputs):
    return [b + sum(w * x for w, x in zip(row, inputs)) for row, b in zip(matrix, bias)]


def paired_activation(values, scale):
    normalized = [v / scale for v in values]
    return [min(1.0, x * x) for x in normalized] + [min(1.0, max(0.0, x)) for x in normalized]


class PikaCPU:
    def __init__(self, document: dict):
        if document.get("schema") != MODEL_SCHEMA or document.get("classes") != ["win", "loss", "draw"]:
            raise ValueError("unsupported adapted CPU export")
        self.spec, self.weights = document["spec"], document["weights"]
        spec = self.spec
        if (set(spec) != {"features", "architecture", "hidden", "tail", "heads"}
                or spec["architecture"] not in ("single", "dual_clip", "dual_product", "pika_tail", "context_linear")
                or type(spec["hidden"]) is not int or not 2 <= spec["hidden"] <= 4096 or spec["hidden"] % 2
                or spec["tail"] != 16 or spec["heads"] not in (1, 16)
                or spec["heads"] != 1 and spec["architecture"] != "pika_tail"):
            raise ValueError("invalid adapted CPU architecture")
        h, t, n = spec["hidden"], spec["tail"], spec["heads"]
        width = h * (2 if spec["architecture"] == "dual_clip" else 1)
        dimensions = feature_dimensions(spec["features"])
        shapes = {"pieces.weight": (dimensions, h),
                  "context.weight": (width, 17), "hidden_bias": (h,)}
        if spec["architecture"] == "context_linear":
            shapes = {"context.weight": (3, 17), "context.bias": (3,)}
        elif spec["architecture"] == "pika_tail":
            for key, incoming, outgoing in (("fc0", width, t), ("fc1", 2 * t, t), ("fc2", 4 * t, 3)):
                shapes["tail." + key + "_weight"] = (n, outgoing, incoming)
                shapes["tail." + key + "_bias"] = (n, outgoing)
        else:
            shapes.update({"output.weight": (3, width), "output.bias": (3,)})
        if set(self.weights) != set(shapes):
            raise ValueError("adapted weight names differ")
        for name, shape in shapes.items():
            self._shape(self.weights[name], shape)

    @classmethod
    def _shape(cls, value, shape):
        if not shape:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("nonfinite or invalid adapted weight")
        elif not isinstance(value, list) or len(value) != shape[0]:
            raise ValueError("adapted weight shape differs")
        else:
            for child in value:
                cls._shape(child, shape[1:])

    @classmethod
    def load(cls, path: Path):
        return cls(json.loads(path.read_text()))

    def predict(self, record: dict) -> tuple:
        kind, h = self.spec["architecture"], self.spec["hidden"]
        f = extract_adapted(record, self.spec["features"], 1 if kind == "single" else 2, self.spec["heads"])
        w = self.weights
        if kind == "context_linear":
            logits = affine(w["context.weight"], w["context.bias"], f.context)
            exponents = [math.exp(v - max(logits)) for v in logits]
            total = sum(exponents)
            return tuple(v / total for v in exponents)
        accumulators = []
        for ids in f.views:
            values = w["hidden_bias"].copy()
            for index in ids:
                for unit, weight in enumerate(w["pieces.weight"][index]):
                    values[unit] += weight
            accumulators.append(values)
        projected = affine(w["context.weight"], [0.0] * len(w["context.weight"]), f.context)
        if kind in ("single", "dual_clip"):
            flat = [x for view in accumulators for x in view]
            transformed = [min(1.0, max(0.0, x + c)) for x, c in zip(flat, projected)]
        else:
            half = h // 2
            product = [min(2.0, max(0.0, v[i])) * min(2.0, max(0.0, v[i + half])) / 4
                       for v in accumulators for i in range(half)]
            transformed = [x + c for x, c in zip(product, projected)]
        if kind == "pika_tail":
            def layer(name, values):
                return affine(w["tail." + name + "_weight"][f.head], w["tail." + name + "_bias"][f.head], values)
            first = layer("fc0", transformed)
            a = paired_activation(first, 2.0)
            b = paired_activation(layer("fc1", a), 1.0)
            logits = layer("fc2", a + b)
            score = first[-2] - first[-1]
            logits[0] += score
            logits[1] -= score
        else:
            logits = affine(w["output.weight"], w["output.bias"], transformed)
        exponents = [math.exp(v - max(logits)) for v in logits]
        total = sum(exponents)
        return tuple(v / total for v in exponents)
