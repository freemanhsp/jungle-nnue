"""一次冻结确认；完整历史缓存、分量等权与先平均种子的配对推断。

更新日期：2026-12-03。此模块的导入不读取实验数据或加载模型。
输入 freeze 使用 jungle-search-leaf-frozen-models-v1，包含 conditions
（O/L/P/PT/CAP 到实际条件名）、seeds、confirmation_opened=False 和
15 个训练 trial 的模型绑定。inputs 绑定 freeze/package/structure/
teacher_protocol/teacher_build/cache_responses/cache_identities/
cache_requests/cache_raw_responses/cache_audit；缓存来自本轮 TRAIN/dev。
"""

from collections import defaultdict
from contextlib import ExitStack
import gzip
import json
import math
from pathlib import Path
import time

import numpy as np

from .data.development import sha256_file
from .data.search_leaf_labels import (component_weights, decisions_from_rows,
    request_identity, rows_from_labels, selected_candidates, write_rows)
from .data.search_leaf_sampling import request
from .data.standard_dataset import native_config
from .data.supervision_study import committed_config, provenance
from .data.teacher_pv_prefix import audited_copy
from .data.teacher_session import TeacherSession
from .engine.rules import Position, adjudicate
from .engine.teacher import write_json
from .engine.teacher_v2 import label
from .engine.verification import independent_play
from .leaf_teacher_check import ask_checked
from .standard_evaluation import teacher_scores

SEEDS = [1729, 1730, 1731]
ROLES = ("O", "L", "P", "PT", "CAP")
FREEZE_SCHEMA = "jungle-search-leaf-frozen-models-v1"
RESULT_SCHEMA = "jungle-search-leaf-confirmation-result-v1"
INPUTS = {"freeze", "package", "structure", "teacher_protocol", "teacher_build",
          "cache_responses", "cache_identities", "cache_requests",
          "cache_raw_responses", "cache_audit"}


def _path(root, value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("confirmation paths must be project-relative")
    return root / path


def _bound(root, item):
    path = _path(root, item["path"])
    if sha256_file(path) != item["sha256"]:
        raise ValueError("confirmation binding changed: " + item["path"])
    if "bytes" in item and path.stat().st_size != item["bytes"]:
        raise ValueError("confirmation binding size differs")
    return path


def bound_inputs(root, cfg):
    """Check the entire model inventory before opening cache or candidate content."""
    if (set(cfg["inputs"]) != INPUTS or cfg.get("seeds") != SEEDS
            or set(cfg.get("conditions", {})) != set(ROLES)
            or any(not isinstance(n, str) or not n or Path(n).name != n
                   for n in cfg["conditions"].values())
            or len(set(cfg["conditions"].values())) != 5
            or cfg.get("visits") != 64
            or cfg.get("bootstrap") != {"resamples": 10000, "seed": 1729}
            or type(cfg.get("min_components")) is not int or cfg["min_components"] < 24):
        raise ValueError("frozen confirmation recipe differs")
    freeze = json.loads(_bound(root, cfg["inputs"]["freeze"]).read_text())
    if (freeze.get("schema") != FREEZE_SCHEMA
            or freeze.get("confirmation_opened") is not False
            or freeze.get("seeds") != SEEDS
            or freeze.get("conditions") != cfg["conditions"]):
        raise ValueError("all models must be frozen before confirmation")
    expected = {(name, seed) for name in cfg["conditions"].values() for seed in SEEDS}
    models = freeze.get("models", [])
    if (len(models) != 15 or {(m["condition"], m["seed"]) for m in models} != expected):
        raise ValueError("all fifteen unique condition/seed models must be frozen")
    for model in models:
        for field, hash_field in (("path", "sha256"), ("checkpoint_path", "checkpoint_sha256")):
            _bound(root, {"path": model[field], "sha256": model[hash_field]})
        if (type(model["selected_epoch"]) is not int
                or model["selected_epoch"] not in [0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64]
                or type(model["selected_step"]) is not int or model["selected_step"] < 0
                or not isinstance(model["protocol_sha256"], str) or len(model["protocol_sha256"]) != 64
                or not isinstance(model.get("selected_sha256"), str) or len(model["selected_sha256"]) != 64
                or model.get("spec", {}).get("kind") not in ("f1", "transfer")):
            raise ValueError("frozen model identity is incomplete")
        role = next(r for r, name in cfg["conditions"].items() if name == model["condition"])
        if role in ("O", "L"):
            if model["spec"] != {"kind": "f1"} or model.get("train_split") != role:
                raise ValueError("sampling conditions must preserve F1 and their TRAIN arm")
        else:
            expected = {"kind": "transfer", "hidden": 128,
                        "relations": "both" if role == "PT" else "none", "mirror": True}
            if role == "CAP":
                expected["hidden"] = model["spec"].get("hidden")
                if type(expected["hidden"]) is not int or expected["hidden"] < 128 or expected["hidden"] % 2:
                    raise ValueError("capacity condition width is invalid")
            if model["spec"] != expected or model.get("train_split") not in ("O", "L"):
                raise ValueError("complete feature condition differs from frozen architecture")
    feature_models = [m for m in models if m["condition"] in {cfg["conditions"][r] for r in ("P", "PT", "CAP")}]
    if len({m["train_split"] for m in feature_models}) != 1:
        raise ValueError("feature and capacity conditions must use the same selected TRAIN arm")
    for item in cfg["inputs"].values():
        _bound(root, item)
    return freeze


def confirmation_candidates(package, structure, minimum):
    candidates = selected_candidates(package, confirmation=True)
    assignments = package["split_plan"]["assignments"]
    groups = sorted({assignments[c["episode_id"]]["group_id"] for c in candidates})
    if (package.get("schema") != "jungle-search-leaf-candidates-v1"
            or structure.get("schema") != "jungle-search-leaf-confirmation-structure-v1"
            or structure.get("teacher_scored") is not False
            or structure.get("model_evaluated") is not False
            or structure.get("candidate_ids") != [c["id"] for c in candidates]
            or structure.get("groups") != groups or len(groups) < minimum
            or len(candidates) != len({c["id"] for c in candidates})):
        raise ValueError("frozen unscored confirmation membership differs")
    ids = {c["id"] for c in candidates}
    for decision in package["decisions"]:
        if assignments.get(decision["episode_id"], {}).get("role") == "confirmation":
            if (decision["parent_id"] not in ids or len(decision["children"]) != 2
                    or not set(decision["children"]) <= ids):
                raise ValueError("confirmation decision pair is incomplete")
    return candidates


def _compact(response):
    return {k: response[k] for k in ("id", "state", "winner", "action")} | {
        "search_stages": [{"values": s["values"]} for s in response["search_stages"]]}


def _terminal(candidate):
    p = Position.from_dict(candidate["position"]); outcome = adjudicate(p)
    if outcome is None:
        raise ValueError("exact terminal label requested for nonterminal")
    return {"id": candidate["id"], "state": {"side": p.side},
            "winner": outcome.winner, "action": None, "search_stages": []}


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _transport(root, request_item, response_item, teacher_binding):
    requests = _jsonl(_bound(root, request_item)); responses = _jsonl(_bound(root, response_item))
    if (len(requests) != len(responses)
            or len(requests) != len({r["id"] for r in requests})):
        raise ValueError("teacher transport membership differs")
    result = {}
    for req, response in zip(requests, responses):
        key = request_identity(req, teacher_binding)
        if (req.get("mode") != "root" or req.get("visits") != 64
                or req["id"] != response["id"] or key in result):
            raise ValueError("teacher transport identity differs")
        result[key] = (req, response)
    return result


def cache(root, cfg, package, teacher_binding):
    """Require full request bindings; never use a board-only cache key."""
    source = cfg["inputs"]
    responses = json.loads(_bound(root, source["cache_responses"]).read_text())
    identities = json.loads(_bound(root, source["cache_identities"]).read_text())
    audit = json.loads(_bound(root, source["cache_audit"]).read_text())
    if (audit.get("ready_for_training") is not True
            or audit.get("independent_native_replay_audit") is not True
            or audit.get("confirmation_scored") is not False):
        raise ValueError("source cache was not independently audited before confirmation")
    old = selected_candidates(package); episodes = {e["id"]: e for e in package["games"]}
    if (set(identities) != {c["id"] for c in old}
            or set(responses) != set(identities.values())):
        raise ValueError("TRAIN/dev cache inventory differs or includes confirmation")
    transport = _transport(root, source["cache_requests"], source["cache_raw_responses"], teacher_binding)
    for candidate in old:
        req = request(candidate, episodes[candidate["episode_id"]], visits=64)
        key = request_identity(req, teacher_binding)
        if identities[candidate["id"]] != key:
            raise ValueError("cached complete history/budget/teacher identity differs")
        saved = responses[key]
        if saved["id"] not in identities or identities[saved["id"]] != key:
            raise ValueError("cached response source identity differs")
        if adjudicate(Position.from_dict(candidate["position"])) is not None:
            exact = _terminal(candidate)
            if ({k: v for k, v in saved.items() if k != "id"}
                    != {k: v for k, v in exact.items() if k != "id"}):
                raise ValueError("cached terminal probability differs from exact rules")
        elif key not in transport or _compact(transport[key][1]) != saved:
            raise ValueError("cached label is not bound to original transport")
    if set(transport) != {k for k, response in responses.items() if response["winner"] is None}:
        raise ValueError("source cache transport coverage differs")
    return responses, transport


def _check_request(req, candidate):
    state = req["initial"]
    for move in req["moves"]:
        state = independent_play(state, move)
    if state != candidate["position"]:
        raise ValueError("complete confirmation history replay differs")


def confirmed_rows(package, candidates, responses, identities):
    if set(identities) != {c["id"] for c in candidates} or set(responses) != set(identities.values()):
        raise ValueError("confirmation response membership differs")
    rows = rows_from_labels(package, candidates, responses, identities)
    for row in rows:
        row["terminal"] = adjudicate(Position.from_dict(row["position"])) is not None
    component_weights([r for r in rows if not r["terminal"]])
    decisions = decisions_from_rows(package, rows)
    return rows, decisions


def _decisions(rows, p, decisions, same_inventory=False):
    by_id = {r["id"]: (r, v) for r, v in zip(rows, p)}; groups = defaultdict(list)
    for d in decisions:
        if (not d["all_children_nonterminal"] or d["gap"] < .05
                or (same_inventory and not d["same_inventory"])):
            continue
        if not all(i in by_id for i in d["children"]):
            raise ValueError("decision prediction pair is incomplete")
        # A child has the other side to move; convert its WLD to parent utility.
        predicted = [by_id[i][1][1] - by_id[i][1][0] for i in d["children"]]
        ties = [i for i, value in enumerate(predicted) if max(predicted) - value <= 1e-8]
        truth = d["parent_utilities"]; best = max(truth)
        groups[d["group_id"]].append((best - sum(truth[i] for i in ties) / len(ties),
            sum(best - truth[i] <= .01 for i in ties) / len(ties), float(len(ties) > 1)))
    names = ("teacher_utility_regret", "top_choice_accuracy", "prediction_tie_fraction")
    per = {g: {k: sum(v[i] for v in values) / len(values) for i, k in enumerate(names)}
           for g, values in groups.items()}
    return {"decision_groups": sum(map(len, groups.values())), "components": len(per), "per_component": per,
            **{k: sum(v[k] for v in per.values()) / len(per) for k in names if per}}


def score(rows, p, decisions):
    p = np.asarray(p, dtype=np.float64)
    if (p.shape != (len(rows), 3) or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)):
        raise ValueError("invalid confirmation prediction simplex or membership")
    nonterminal = [i for i, r in enumerate(rows) if not r["terminal"]]
    result = {"metrics": teacher_scores([rows[i] for i in nonterminal], p[nonterminal].tolist()),
              "decisions": _decisions(rows, p, decisions),
              "same_inventory_decisions": _decisions(rows, p, decisions, True), "strata": {}}
    for arm in ("O", "L"):
        indices = [i for i in nonterminal if rows[i]["arm"] == arm]
        result["strata"][arm] = (teacher_scores([rows[i] for i in indices], p[indices].tolist())
            if indices else {"rows": 0, "components": 0, "per_component": {}})
    modal = [i for i in nonterminal if rows[i]["target_wld"][0] != rows[i]["target_wld"][1]
             and max(rows[i]["target_wld"][:2]) > rows[i]["target_wld"][2]]
    wrong = [i for i in modal if (p[i, 0] - p[i, 1]) *
             (rows[i]["target_wld"][0] - rows[i]["target_wld"][1]) <= 0]
    result["teacher_modal_direction"] = {"rows": len(modal), "wrong_or_tied": len(wrong),
        "wrong_and_model_opposite_probability_at_least_0_9": int(sum(max(p[i, :2]) >= .9 for i in wrong)),
        "scope": "teacher modal W/L; this is not an independently proved forced outcome"}
    return result


def paired_comparison(trials, first, second, section, metric, level, seed=1729, resamples=10000):
    """Average seeds within components before resampling paired components."""
    if level not in (.95, .9875) or resamples != 10000 or seed != 1729:
        raise ValueError("confirmation bootstrap recipe differs")
    def vectors(name):
        selected = [t for t in trials if t["condition"] == name]
        if len(selected) != 3 or sorted(t["seed"] for t in selected) != SEEDS:
            raise ValueError("comparison requires each of the three frozen seeds")
        result = []
        for trial in sorted(selected, key=lambda t: t["seed"]):
            value = trial
            for part in section:
                value = value[part]
            result.append({g: v[metric] for g, v in value["per_component"].items()})
        return result
    left, right = vectors(first), vectors(second)
    memberships = [set(v) for v in left + right]
    if any(s != memberships[0] for s in memberships):
        raise ValueError("paired component membership differs; do not silently intersect")
    groups = sorted(memberships[0])
    differences = {g: float(np.mean([v[g] for v in left]) - np.mean([v[g] for v in right])) for g in groups}
    result = {"first": first, "second": second, "section": list(section), "metric": metric,
        "components": len(groups), "component_differences": differences,
        "mean_difference": float(np.mean(list(differences.values()))) if groups else None,
        "interval_level": level, "bootstrap_resamples": resamples, "bootstrap_seed": seed,
        "percentile_interval": None, "seed_handling": "three seeds averaged within each paired component",
        "support": "no eligible paired components" if not groups else "only one independent component" if len(groups) == 1 else "paired independent components"}
    if len(groups) >= 2:
        values = np.asarray(list(differences.values())); generator = np.random.default_rng(seed)
        draws = generator.integers(len(values), size=(resamples, len(values)))
        tail = (1 - level) / 2
        result["percentile_interval"] = np.quantile(values[draws].mean(1), [tail, 1 - tail]).tolist()
    return result


def comparisons(trials, conditions):
    primary = {}
    for first, second, section, metric in (
            ("L", "O", ("strata", "L"), "teacher_kl"),
            ("L", "O", ("same_inventory_decisions",), "teacher_utility_regret"),
            ("PT", "P", ("metrics",), "teacher_kl"),
            ("PT", "P", ("same_inventory_decisions",), "teacher_utility_regret")):
        key = first + " minus " + second + " / " + "/".join(section) + " / " + metric
        primary[key] = paired_comparison(trials, conditions[first], conditions[second], section, metric, .9875)
    secondary = {}
    for first, second in (("PT", "CAP"), ("CAP", "P")):
        for section, metric in ((("metrics",), "teacher_kl"), (("same_inventory_decisions",), "teacher_utility_regret")):
            key = first + " minus " + second + " / " + metric
            secondary[key] = paired_comparison(trials, conditions[first], conditions[second], section, metric, .95)
    return {"primary": primary, "capacity_descriptive": secondary,
            "primary_family": "four predeclared comparisons; each 98.75% percentile interval",
            "direction": "negative is better for the first condition",
            "limits": "finite component bootstrap; training seeds do not increase independent data support"}


def _teacher_binding(root, cfg):
    native = native_config(root, cfg)
    build_path = root / native["output"] / "build.json"
    if build_path.resolve() != _bound(root, cfg["inputs"]["teacher_build"]).resolve():
        raise ValueError("teacher protocol/build binding differs")
    return native, {"protocol": cfg["inputs"]["teacher_protocol"]["sha256"], "build": sha256_file(build_path)}


def _size(output, limit):
    size = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    if size > limit:
        raise ValueError("confirmation artifact budget exceeded")
    return size


def _limits(cfg):
    limits = cfg["limits"]
    for field in ("seconds", "teacher_seconds", "artifact_bytes", "max_responses"):
        if type(limits.get(field)) not in (int, float) or not math.isfinite(limits[field]) or limits[field] <= 0:
            raise ValueError("confirmation limits must be finite and positive")
    if limits["teacher_seconds"] > limits["seconds"]:
        raise ValueError("teacher limit exceeds total confirmation limit")
    if (type(limits["artifact_bytes"]) is not int or type(limits["max_responses"]) is not int
            or type(cfg.get("evaluation_batch_size", 64)) is not int
            or not 1 <= cfg.get("evaluation_batch_size", 64) <= 256):
        raise ValueError("confirmation response/storage/batch limits differ")
    if ("verification_seconds" in limits and (type(limits["verification_seconds"]) not in (int, float)
            or not math.isfinite(limits["verification_seconds"]) or limits["verification_seconds"] <= 0)):
        raise ValueError("invalid confirmation verification limit")
    return limits


def _predict(root, model_item, rows, deadline, batch_size):
    # Loading is deliberately deferred until the fifteen-model gate has passed.
    import torch
    from .leaf_transfer_training import CHECKPOINT_SCHEMA, _initialize, _tensors, probabilities
    from .supervision_training import digest_state
    torch.set_num_threads(2)
    checkpoint = torch.load(_path(root, model_item["checkpoint_path"]), map_location="cpu", weights_only=True)
    expected = {"schema": CHECKPOINT_SCHEMA, "spec": model_item["spec"], "seed": model_item["seed"],
        "condition": model_item["condition"], "epoch": model_item["selected_epoch"],
        "step": model_item["selected_step"], "protocol_sha256": model_item["protocol_sha256"],
        "train_split": model_item["train_split"]}
    if any(checkpoint.get(k) != v for k, v in expected.items()):
        raise ValueError("frozen checkpoint condition/seed/step/protocol differs")
    portable = json.loads(_path(root, model_item["path"]).read_text())
    if portable.get("provenance") != {"protocol_sha256": model_item["protocol_sha256"],
            "condition": model_item["condition"], "seed": model_item["seed"], "step": model_item["selected_step"]}:
        raise ValueError("frozen portable model provenance differs")
    model = _initialize(model_item["spec"], model_item["seed"]); model.load_state_dict(checkpoint["model"], strict=True)
    if digest_state(model) != model_item["selected_sha256"]:
        raise ValueError("frozen selected parameter identity differs")
    indices = [i for i, row in enumerate(rows) if not row["terminal"]]
    selected = [rows[i] for i in indices]; inputs = _tensors(selected, model_item["spec"])[0]
    p = probabilities(model, inputs, model_item["spec"], batch_size, deadline=deadline)
    independent = probabilities(model, inputs, model_item["spec"], batch_size, independent=True, deadline=deadline)
    error = float(np.abs(p - independent).max())
    if error > 1e-5:
        raise ValueError("confirmation independent NumPy/Torch forward differs")
    result = np.asarray([row["target_wld"] for row in rows], dtype=np.float64)
    result[indices] = independent
    return result, error


def run(root, protocol):
    root = Path(root); protocol = Path(protocol)
    if not protocol.is_absolute():
        protocol = root / protocol
    cfg = committed_config(root, protocol); freeze = bound_inputs(root, cfg); _limits(cfg)
    output = _path(root, cfg["output"]); output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter(); deadline = started + cfg["limits"]["seconds"]
    write_json(output / "opening.json", {"freeze_sha256": cfg["inputs"]["freeze"]["sha256"],
        "protocol_sha256": sha256_file(protocol), "purpose": "one-time opening; preserve partial runs rather than reopen"})
    package = json.loads(_path(root, cfg["inputs"]["package"]["path"]).read_text())
    structure = json.loads(_path(root, cfg["inputs"]["structure"]["path"]).read_text())
    candidates = confirmation_candidates(package, structure, cfg["min_components"])
    native_cfg, teacher_binding = _teacher_binding(root, cfg)
    cached, old_transport = cache(root, cfg, package, teacher_binding)
    episodes = {e["id"]: e for e in package["games"]}
    requests = {c["id"]: request(c, episodes[c["episode_id"]], visits=64) for c in candidates}
    identities = {identifier: request_identity(req, teacher_binding) for identifier, req in requests.items()}
    responses = {}; calls = reused = 0; completions = []; reuse_keys = set()
    teacher_started = time.perf_counter()
    teacher_deadline = min(deadline, teacher_started + cfg["limits"]["teacher_seconds"])
    with ExitStack() as stack:
        native = None
        for index, candidate in enumerate(candidates):
            if time.perf_counter() >= deadline:
                raise TimeoutError("confirmation total deadline")
            _check_request(requests[candidate["id"]], candidate)
            key = identities[candidate["id"]]
            if key not in responses:
                if adjudicate(Position.from_dict(candidate["position"])) is not None:
                    responses[key] = _terminal(candidate)
                elif key in cached:
                    responses[key] = cached[key]; reused += 1; reuse_keys.add(key)
                else:
                    if calls >= cfg["limits"]["max_responses"]:
                        raise ValueError("confirmation teacher response budget exceeded")
                    if time.perf_counter() >= teacher_deadline:
                        raise TimeoutError("confirmation teacher deadline")
                    if native is None:
                        native = stack.enter_context(TeacherSession(root, native_cfg, output / "transport", teacher_deadline))
                    response, changes = ask_checked(native, requests[candidate["id"]]); calls += 1
                    responses[key] = _compact(response)
                    if changes:
                        completions.append({"request_id": candidate["id"], "changes": changes})
            if (index + 1) % 32 == 0:
                _size(output, cfg["limits"]["artifact_bytes"])
                write_json(output / "progress.json", {"rows": index + 1, "total": len(candidates), "calls": calls})
                print("confirmation labels", index + 1, "/", len(candidates), "calls", calls, flush=True)
    teacher_seconds = time.perf_counter() - teacher_started
    write_json(output / "compact-responses.json", responses); write_json(output / "request-identities.json", identities)
    write_json(output / "cache-reuse.json", {"keys": sorted(reuse_keys), "teacher_binding": teacher_binding,
        "source_inputs": {k: v for k, v in cfg["inputs"].items() if k.startswith("cache_")}})
    write_json(output / "prefix-audit-completions.json", completions)
    rows, decisions = confirmed_rows(package, candidates, responses, identities)
    row_binding = write_rows(root, output / "rows.jsonl", rows); write_json(output / "decisions.json", decisions)
    trials = []; prediction_dir = output / "predictions"; prediction_dir.mkdir()
    for model_item in freeze["models"]:
        p, error = _predict(root, model_item, rows, deadline, cfg.get("evaluation_batch_size", 64))
        filename = model_item["condition"] + "-seed" + str(model_item["seed"]) + ".json.gz"
        path = prediction_dir / filename
        with gzip.open(path, "xt") as stream:
            json.dump({"ids": [r["id"] for r in rows], "probabilities": p.tolist()}, stream, allow_nan=False)
        trials.append({"condition": model_item["condition"], "seed": model_item["seed"],
            "selected_epoch": model_item["selected_epoch"], "selected_step": model_item["selected_step"],
            "model_sha256": model_item["sha256"], "checkpoint_sha256": model_item["checkpoint_sha256"],
            "independent_forward_error": error, "predictions": {"path": path.relative_to(root).as_posix(),
                "sha256": sha256_file(path)}, **score(rows, p, decisions)})
        _size(output, cfg["limits"]["artifact_bytes"])
        print("confirmation model", model_item["condition"], model_item["seed"], flush=True)
    result = {**provenance(root, protocol), "schema": RESULT_SCHEMA, "freeze_sha256": cfg["inputs"]["freeze"]["sha256"],
        "trials": trials, "comparisons": comparisons(trials, cfg["conditions"]), "rows_binding": row_binding,
        "rows": len(rows), "components": len({r["group_id"] for r in rows}),
        "terminal_rows_exact_not_statically_predicted": sum(r["terminal"] for r in rows),
        "direct_teacher_calls": calls, "cache_unique_reuses": reused,
        "within_confirmation_request_reuses": len(candidates) - len(responses),
        "teacher_seconds": teacher_seconds, "teacher_binding": teacher_binding,
        "confirmation_opened": True, "model_or_data_selection_performed": False,
        "optimization_steps": 0, "elapsed_seconds": time.perf_counter() - started}
    result["code_sha256"].update({p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted((root / "src/jungle_nnue/pikafish_transfer").glob("*.py"))})
    if time.perf_counter() >= deadline:
        raise TimeoutError("confirmation analysis deadline")
    result["files_sha256"] = {p.relative_to(output).as_posix(): sha256_file(p) for p in sorted(output.rglob("*")) if p.is_file()}
    result["artifact_bytes"] = _size(output, cfg["limits"]["artifact_bytes"])
    bound_inputs(root, cfg); write_json(output / "result.json", result)
    return result


def verify(root, protocol):
    """Independently replay labels and rescore saved vectors; never call a model/teacher."""
    root = Path(root); protocol = Path(protocol)
    if not protocol.is_absolute():
        protocol = root / protocol
    cfg = committed_config(root, protocol); freeze = bound_inputs(root, cfg); _limits(cfg)
    output = _path(root, cfg["output"]); destination = output / "verification.json"
    if destination.exists():
        raise ValueError("preserve existing confirmation verification")
    started = time.perf_counter(); deadline = started + cfg["limits"].get("verification_seconds", cfg["limits"]["seconds"])
    result = json.loads((output / "result.json").read_text())
    if (result.get("schema") != RESULT_SCHEMA or result.get("protocol_sha256") != sha256_file(protocol)
            or result.get("freeze_sha256") != cfg["inputs"]["freeze"]["sha256"]
            or result.get("confirmation_opened") is not True
            or result.get("model_or_data_selection_performed") is not False or result.get("optimization_steps") != 0):
        raise ValueError("confirmation result identity differs")
    for path, expected in result["files_sha256"].items():
        _bound(root, {"path": (output / path).relative_to(root).as_posix(), "sha256": expected})
    for path, expected in result["code_sha256"].items():
        _bound(root, {"path": path, "sha256": expected})
    package = json.loads(_path(root, cfg["inputs"]["package"]["path"]).read_text())
    structure = json.loads(_path(root, cfg["inputs"]["structure"]["path"]).read_text())
    candidates = confirmation_candidates(package, structure, cfg["min_components"])
    _, teacher_binding = _teacher_binding(root, cfg); cached, old_transport = cache(root, cfg, package, teacher_binding)
    identities = json.loads((output / "request-identities.json").read_text())
    responses = json.loads((output / "compact-responses.json").read_text())
    new_transport = {}
    if (output / "transport").exists():
        new_transport = _transport(root,
            {"path": (output / "transport/requests.jsonl").relative_to(root).as_posix(), "sha256": sha256_file(output / "transport/requests.jsonl")},
            {"path": (output / "transport/responses.jsonl").relative_to(root).as_posix(), "sha256": sha256_file(output / "transport/responses.jsonl")}, teacher_binding)
    episodes = {e["id"]: e for e in package["games"]}; checked = set(); reuse_keys = set(); audited_keys = set()
    new_keys = set()
    for candidate in candidates:
        if time.perf_counter() >= deadline:
            raise TimeoutError("independent confirmation verification deadline")
        req = request(candidate, episodes[candidate["episode_id"]], visits=64)
        _check_request(req, candidate); key = request_identity(req, teacher_binding)
        if identities.get(candidate["id"]) != key:
            raise ValueError("confirmation complete history/cache identity differs")
        if key in checked:
            continue
        checked.add(key)
        if adjudicate(Position.from_dict(candidate["position"])) is not None:
            expected = _terminal(candidate)
            if label(responses[key]) != label(expected) or responses[key]["winner"] != expected["winner"]:
                raise ValueError("terminal confirmation label is not exact")
        else:
            if key in cached:
                reuse_keys.add(key); original_req, raw = old_transport[key]
            elif key in new_transport:
                original_req, raw = new_transport[key]; new_keys.add(key)
            else:
                raise ValueError("confirmation label has no saved full-history transport")
            response, _, _ = audited_copy(original_req, raw)
            audited_keys.add(key)
            if _compact(response) != responses[key]:
                raise ValueError("confirmation compact label differs from independently audited native bytes")
    rows, decisions = confirmed_rows(package, candidates, responses, identities)
    if rows != _jsonl(_bound(root, result["rows_binding"])) or decisions != json.loads((output / "decisions.json").read_text()):
        raise ValueError("confirmation explicit weights/labels/decisions differ")
    reuse = json.loads((output / "cache-reuse.json").read_text())
    if (reuse["keys"] != sorted(reuse_keys) or reuse["teacher_binding"] != teacher_binding
            or reuse["source_inputs"] != {k: v for k, v in cfg["inputs"].items() if k.startswith("cache_")}
            or result["teacher_binding"] != teacher_binding or result["cache_unique_reuses"] != len(reuse_keys)
            or set(new_transport) != new_keys or result["direct_teacher_calls"] != len(new_keys)
            or result["within_confirmation_request_reuses"] != len(candidates) - len(responses)):
        raise ValueError("confirmation cache reuse provenance differs")
    expected_models = {(m["condition"], m["seed"]): m for m in freeze["models"]}
    if len(result["trials"]) != 15 or {(t["condition"], t["seed"]) for t in result["trials"]} != set(expected_models):
        raise ValueError("confirmation fifteen-model prediction inventory differs")
    vectors = 0
    for trial in result["trials"]:
        model = expected_models[trial["condition"], trial["seed"]]
        if (trial["model_sha256"] != model["sha256"] or trial["checkpoint_sha256"] != model["checkpoint_sha256"]
                or trial["selected_epoch"] != model["selected_epoch"] or trial["selected_step"] != model["selected_step"]):
            raise ValueError("confirmation trial model identity differs")
        with gzip.open(_bound(root, trial["predictions"]), "rt") as stream:
            saved = json.load(stream)
        if saved["ids"] != [r["id"] for r in rows]:
            raise ValueError("confirmation prediction row membership differs")
        p = np.asarray(saved["probabilities"], dtype=np.float64)
        for index, row in enumerate(rows):
            if row["terminal"] and p[index].tolist() != row["target_wld"]:
                raise ValueError("terminal prediction was not exact")
        measured = score(rows, p, decisions)
        if any(trial[k] != v for k, v in measured.items()):
            raise ValueError("confirmation saved prediction metrics differ")
        vectors += len(rows)
    if comparisons(result["trials"], cfg["conditions"]) != result["comparisons"]:
        raise ValueError("seed-averaged paired bootstrap recomputation differs")
    if time.perf_counter() >= deadline:
        raise TimeoutError("independent confirmation analysis deadline")
    verification = {"schema": "jungle-search-leaf-confirmation-verification-v1", "passed": True,
        "result_sha256": sha256_file(output / "result.json"), "models": 15, "prediction_vectors": vectors,
        "independently_replayed_complete_requests": len(candidates), "native_responses_audited": len(audited_keys),
        "teacher_calls_repeated": 0, "model_forward_repeated": False, "optimization_steps": 0,
        "elapsed_seconds": time.perf_counter() - started}
    write_json(destination, verification); return verification
