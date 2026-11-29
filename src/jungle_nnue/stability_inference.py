"""Independent standard-library inference for the stability format."""
import json
import math
from .pikafish_features import extract_adapted, feature_dimensions
from .pikafish_inference import PikaCPU, affine, paired_activation
from .stability_spec import EXPORT_SCHEMA, LAYOUTS, head_map, validate_spec


class StabilityCPU:
    def __init__(self, document):
        if document.get("schema") != EXPORT_SCHEMA or document.get("classes") != ["win", "loss", "draw"]:
            raise ValueError("unsupported stability CPU format")
        self.spec, self.weights = document["spec"], document["weights"]
        validate_spec(self.spec)
        h, n = self.spec["hidden"], LAYOUTS[self.spec["head_layout"]]
        self.mapping = head_map(self.spec["head_layout"])
        tails = n if self.spec["head_mode"] == "independent" else 1
        shapes = {"pieces.weight": (feature_dimensions(self.spec["features"]), h),
                  "context.weight": (h, 17), "hidden_bias": (h,)}
        for key, incoming, outgoing in (("fc0", h, 16), ("fc1", 32, 16), ("fc2", 64, 3)):
            shapes["tail." + key + "_weight"] = (tails, outgoing, incoming)
            shapes["tail." + key + "_bias"] = (tails, outgoing)
        if self.spec["head_mode"] == "shared_residual":
            shapes.update(correction_weight=(n, 3, h), correction_bias=(n, 3))
        if set(shapes) != set(self.weights):
            raise ValueError("stability weight names differ")
        for name, shape in shapes.items():
            PikaCPU._shape(self.weights[name], shape)

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text()))

    def predict(self, record):
        f = extract_adapted(record, self.spec["features"], 2, 16)
        h, w = self.spec["hidden"], self.weights
        raw = []
        for ids in f.views:
            v = w["hidden_bias"].copy()
            for index in ids:
                for unit, weight in enumerate(w["pieces.weight"][index]):
                    v[unit] += weight
            raw.append(v)
        product = [min(2., max(0., v[i])) * min(2., max(0., v[i + h // 2])) / 4 for v in raw for i in range(h // 2)]
        context = affine(w["context.weight"], [0.] * h, f.context)
        value = [p + c for p, c in zip(product, context)]
        selected = self.mapping[f.head]
        tail = selected if self.spec["head_mode"] == "independent" else 0
        def layer(name, x):
            return affine(w["tail." + name + "_weight"][tail], w["tail." + name + "_bias"][tail], x)
        first = layer("fc0", value)
        a = paired_activation(first, 2.)
        b = paired_activation(layer("fc1", a), 1.)
        logits = layer("fc2", a + b)
        logits[0] += first[-2] - first[-1]
        logits[1] -= first[-2] - first[-1]
        if self.spec["head_mode"] == "shared_residual":
            correction = affine(w["correction_weight"][selected], w["correction_bias"][selected], value)
            logits = [v + c for v, c in zip(logits, correction)]
        exp = [math.exp(v - max(logits)) for v in logits]
        total = sum(exp)
        return tuple(v / total for v in exp)
