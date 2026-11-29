"""Versioned head sharing and size choices; no training dependencies."""
from .pikafish_features import feature_dimensions

CHECKPOINT_SCHEMA = "jungle-pika-stability-checkpoint-v1"
EXPORT_SCHEMA = "jungle-pika-stability-json-v1"
LAYOUTS = {"single": 1, "jump_pair": 4, "rat_jump_pair": 16}


def validate_spec(spec):
    if (set(spec) != {"features", "hidden", "tail", "head_layout", "head_mode"}
            or type(spec["hidden"]) is not int or not 2 <= spec["hidden"] <= 4096 or spec["hidden"] % 2
            or spec["tail"] != 16 or spec["head_layout"] not in LAYOUTS
            or spec["head_mode"] not in ("independent", "shared_residual")
            or spec["head_mode"] == "shared_residual" and spec["head_layout"] == "single"):
        raise ValueError("unsupported stability model specification")
    feature_dimensions(spec["features"])


def head_map(layout):
    if layout not in LAYOUTS:
        raise ValueError("unknown head layout")
    return tuple(0 if layout == "single" else (h // 4 % 2) * 2 + h % 2 if layout == "jump_pair" else h for h in range(16))


def legacy_spec(spec, heads=16):
    validate_spec(spec)
    return {"features": spec["features"], "architecture": "pika_tail", "hidden": spec["hidden"], "tail": 16, "heads": heads}


def parameter_count(spec):
    validate_spec(spec)
    h, t, d = spec["hidden"], spec["tail"], feature_dimensions(spec["features"])
    tail = h * t + 2 * t * t + 14 * t + 3
    n = LAYOUTS[spec["head_layout"]]
    return (d + 18) * h + (n * tail if spec["head_mode"] == "independent" else tail + n * (3 * h + 3))
