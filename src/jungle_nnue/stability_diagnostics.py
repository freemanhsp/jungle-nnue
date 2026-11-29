"""Train-only nested sampling and additive, component-weighted head diagnostics."""
from collections import Counter, defaultdict
import hashlib
import json
import math

from .pikafish_features import material_bucket
from .accumulators import flip_board
from .stability_spec import head_map


def full_head(row):
    board = row["board"]
    return material_bucket(board) * 4 + material_bucket(flip_board(board))


def ordered_groups(rows, seed):
    return sorted({r["group_id"] for r in rows},
                  key=lambda g: (hashlib.sha256(f"{seed}:{g}".encode()).hexdigest(), g))


def nested_rows(rows, groups):
    selected = set(groups)
    if not selected or not selected <= {r["group_id"] for r in rows}:
        raise ValueError("nested components must be present in training")
    return [r for r in rows if r["group_id"] in selected]


def row_order_sha256(rows):
    metadata = [{k: r[k] for k in ("source", "group_id", "target_wld", "weight")} for r in rows]
    return hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def head_support(rows, layout="rat_jump_pair"):
    mapping = head_map(layout)
    groups, counts, classes = defaultdict(set), Counter(), defaultdict(Counter)
    for row in rows:
        head = mapping[full_head(row)]
        groups[head].add(row["group_id"])
        counts[head] += 1
        classes[head][("win", "loss", "draw")[row["target_wld"].index(1)]] += 1
    return {str(h): {"rows": counts[h], "groups": len(groups[h]),
                     "targets": {c: classes[h][c] for c in ("win", "loss", "draw")}}
            for h in range(max(mapping) + 1)}


def head_contributions(rows, probabilities, rare_heads):
    if len(rows) != len(probabilities) or not rows:
        raise ValueError("head diagnostic prediction count differs")
    group_weights = defaultdict(float)
    for row in rows:
        group_weights[row["group_id"]] += row["weight"]
    contribution, mass = [0.] * 16, [0.] * 16
    wrong_confident = error_mass = confidence = 0.
    for row, p in zip(rows, probabilities):
        if len(p) != 3 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in p) or abs(sum(p) - 1) > 1e-6:
            raise ValueError("invalid head diagnostic probabilities")
        head, truth = full_head(row), row["target_wld"].index(1)
        w = row["weight"] / group_weights[row["group_id"]] / len(group_weights)
        ce = -math.log(max(1e-12, p[truth]))
        contribution[head] += ce * w
        mass[head] += w
        predicted = max(range(3), key=p.__getitem__)
        confidence += max(p) * w
        error_mass += (predicted != truth) * w
        wrong_confident += (predicted != truth and max(p) >= .9) * w
    rare = set(rare_heads)
    return {"full_head_ce_contributions": contribution, "full_head_group_mass": mass,
            "rare_ce_contribution": sum(v for h, v in enumerate(contribution) if h in rare),
            "common_ce_contribution": sum(v for h, v in enumerate(contribution) if h not in rare),
            "rare_group_mass": sum(v for h, v in enumerate(mass) if h in rare),
            "equal_group_cross_entropy": sum(contribution), "equal_group_mean_confidence": confidence,
            "equal_group_error_rate": error_mass, "equal_group_confident_wrong_mass": wrong_confident}
