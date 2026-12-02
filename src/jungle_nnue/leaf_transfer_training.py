"""Bounded O/L and complete-feature training; never opens confirmation splits."""

import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .data.development import sha256_file
from .data.supervision_study import committed_config, provenance
from .engine.context import observation
from .engine.rules import Position, adjudicate
from .engine.teacher import write_json
from .inference import CPUModel
from .method_transfer import scores, decision_sets
from .scale_training import fit_epochs, epoch_batches, earliest_minimum
from .standard_training import initialize, export_core, SPECS
from .supervision_training import digest_state, numpy_probabilities as f1_numpy
from .training import tensors as f1_tensors, export_model as f1_export

CHECKPOINT_SCHEMA = "jungle-leaf-transfer-checkpoint-v1"
RESULT_SCHEMA = "jungle-leaf-transfer-training-result-v1"


def _relative_path(root, value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("experiment paths must be project-relative")
    return root / path


def _bindings(root, cfg):
    if not {"manifest", "decisions", "audit"} <= set(cfg["inputs"]) or set(cfg["inputs"]) - {"manifest", "decisions", "audit"}:
        raise ValueError("training accepts manifest/decisions/audit bindings only")
    for item in cfg["inputs"].values():
        if sha256_file(_relative_path(root, item["path"])) != item["sha256"]:
            raise ValueError("bound training input changed: " + item["path"])


def read_rows(root, item, role):
    """Validate compatible observations without reassigning explicit row weights."""
    path = _relative_path(root, item["path"])
    if sha256_file(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
        raise ValueError("split binding differs")
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    if len(raw) != item["rows"]:
        raise ValueError("split row count differs")
    rows = []; seen = set()
    for r in raw:
        p = Position.from_dict(r["position"])
        obs = observation(p, check_terminal=False)
        q, w = r["target_wld"], r["weight"]
        if (r.get("dataset_schema") != "jungle-standard-teacher-row-v1"
                or r.get("split") != role or any(r.get(k) != v for k, v in obs.items())
                or p.rules.max_plies != 400 or p.rules.max_no_capture != 200
                or p.ply > 400 or p.no_capture > 200
                or not isinstance(r.get("id"), str) or r["id"] in seen
                or not isinstance(r.get("group_id"), str) or not isinstance(r.get("episode_id"), str)
                or not isinstance(q, (list, tuple)) or len(q) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in q)
                or abs(sum(q) - 1) > 1e-6
                or type(w) not in (int, float) or not math.isfinite(w) or w <= 0):
            raise ValueError("invalid standard training row")
        seen.add(r["id"])
        if adjudicate(p) is None:
            rows.append(dict(r))
    if not rows:
        raise ValueError("empty nonterminal split")
    if "effective_rows" in item and len(rows) != item["effective_rows"]:
        raise ValueError("effective row count differs")
    if "components" in item and len({r["group_id"] for r in rows}) != item["components"]:
        raise ValueError("effective component count differs")
    return rows


def load(root, manifest, train_split):
    """Only the requested TRAIN arm and common dev are read, even with reserve metadata."""
    splits = manifest["splits"]
    if train_split not in ("O", "L", "selected", "train") or train_split not in splits or "dev" not in splits:
        raise ValueError("unsupported or unavailable train/dev split")
    output = {"train": read_rows(root, splits[train_split], "train"),
              "dev": read_rows(root, splits["dev"], "dev")}
    for field in ("group_id", "episode_id", "id"):
        if {r[field] for r in output["train"]} & {r[field] for r in output["dev"]}:
            raise ValueError("train/dev overlap: " + field)
    return output


def _spec(spec):
    if spec == {"kind": "f1"}:
        return dict(spec)
    if spec.get("kind") != "transfer":
        raise ValueError("unknown training network")
    from .pikafish_transfer.features import validate_spec
    return {"kind": "transfer", **validate_spec({k: v for k, v in spec.items() if k != "kind"})}


def _initialize(spec, seed):
    if spec["kind"] == "f1":
        return initialize("f1-h64", seed)
    from .pikafish_transfer.model import TransferNetwork
    return TransferNetwork({k: v for k, v in spec.items() if k != "kind"}, seed=seed)


def _tensors(rows, spec):
    if spec["kind"] == "f1":
        return f1_tensors(rows, SPECS["f1-h64"]["schema"])
    from .pikafish_transfer.model import tensors
    return tensors(rows, {k: v for k, v in spec.items() if k != "kind"})


def probabilities(model, inputs, spec, batch_size=128, *, independent=False, deadline=math.inf):
    """Bound every activation batch, including the independent float64 path."""
    if type(batch_size) is not int or not 1 <= batch_size <= 256:
        raise ValueError("evaluation batch size must be in 1..256")
    n = len(inputs[0]); output = []
    if n < 1 or any(len(x) != n for x in inputs):
        raise ValueError("prediction tensor membership differs")
    model.eval()
    independent_model = model
    if independent and spec["kind"] == "transfer":
        # Convert the large embedding once, rather than once per finite activation batch.
        independent_model = {"spec": model.spec,
            "weights": {k: v.detach().cpu().numpy().astype(np.float64) for k, v in model.state_dict().items()}}
    for start in range(0, n, batch_size):
        if time.perf_counter() >= deadline:
            raise TimeoutError("evaluation budget exceeded")
        batch = tuple(v[start:start + batch_size] for v in inputs)
        if independent:
            if spec["kind"] == "f1":
                p = f1_numpy(model, batch)
            else:
                from .pikafish_transfer.inference import numpy_probabilities
                p = numpy_probabilities(independent_model, batch)
        else:
            with torch.no_grad():
                p = model(*batch).softmax(1).cpu().numpy().astype(np.float64)
        if (p.shape != (len(batch[0]), 3) or not np.isfinite(p).all()
                or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)):
            raise ValueError("invalid predicted probabilities")
        output.append(p)
    return np.concatenate(output)


def _arm(row):
    for field in ("sample_arm", "arm", "sample_kind"):
        value = row.get(field)
        if value in ("O", "ordinary"):
            return "O"
        if value in ("L", "leaf", "search-leaf"):
            return "L"
    return None


def measure(rows, p, decisions):
    result = scores(rows, p, decisions)
    result["strata"] = {}
    for arm in ("O", "L"):
        indices = [i for i, r in enumerate(rows) if _arm(r) == arm]
        if indices:
            rs = [rows[i] for i in indices]
            result["strata"][arm] = scores(rs, np.asarray(p)[indices], decision_sets(rs, decisions))["metrics"]
    return result


def _save_predictions(path, rows, p):
    with gzip.open(path, "wt") as stream:
        json.dump({"ids": [r["id"] for r in rows], "probabilities": p.tolist()}, stream, allow_nan=False)


def _read_predictions(path, rows):
    with gzip.open(path, "rt") as stream:
        document = json.load(stream)
    if document["ids"] != [r["id"] for r in rows]:
        raise ValueError("saved prediction membership differs")
    return np.asarray(document["probabilities"], dtype=np.float64)


def _exposure(n, settings, seed):
    generator = torch.Generator().manual_seed(seed); digest = hashlib.sha256(); steps = 0
    for _ in range(max(settings["epochs"])):
        for indices in epoch_batches(n, settings["batch_size"], generator):
            digest.update(indices.numpy().tobytes()); steps += 1
    return {"steps": steps, "samples_seen": n * max(settings["epochs"]), "order_sha256": digest.hexdigest()}


def _portable_indices(rows, count):
    if type(count) is not int or not 1 <= count <= 256:
        raise ValueError("portable validation count must be in 1..256")
    # Fixed metadata spread plus strata endpoints; no target- or error-based selection.
    chosen = []
    for arm in ("O", "L", None):
        ids = [i for i, r in enumerate(rows) if _arm(r) == arm]
        if ids:
            chosen.extend((ids[0], ids[-1]))
    chosen += [round(x) for x in np.linspace(0, len(rows) - 1, min(count, len(rows)))]
    return list(dict.fromkeys(chosen))[:count]


def _export(path, model, spec, binding):
    if spec["kind"] == "f1":
        f1_export(path, export_core(model), binding)
    else:
        from .pikafish_transfer.export import export_model
        export_model(path, model, binding)


def _portable(path, spec, binding):
    document = json.loads(path.read_text())
    if document["provenance"] != binding:
        raise ValueError("portable provenance differs")
    if spec["kind"] == "f1":
        return CPUModel(document)
    from .pikafish_transfer.inference import TransferCPU
    return TransferCPU(document)


def _summary(trials):
    result = {}
    for condition in sorted({r["condition"] for r in trials}):
        members = [r for r in trials if r["condition"] == condition]
        result[condition] = {"seeds": [r["seed"] for r in members],
                             "epochs": [r["selected_epoch"] for r in members]}
        for split in ("train", "dev"):
            result[condition][split] = {key: float(np.mean([r[split]["metrics"][key] for r in members]))
                for key in ("teacher_kl", "teacher_cross_entropy", "teacher_entropy", "utility_mse")}
        result[condition]["dev_strata"] = {arm: {key: float(np.mean([r["dev"]["strata"][arm][key] for r in members]))
            for key in ("teacher_kl", "utility_mse")} for arm in ("O", "L")
            if all(arm in r["dev"]["strata"] for r in members)}
        for section in ("decisions", "same_inventory_decisions"):
            result[condition]["dev_" + section] = {key: float(np.mean([r["dev"][section][key] for r in members]))
                for key in ("teacher_utility_regret", "top_choice_accuracy", "prediction_tie_fraction", "decision_groups", "components")
                if all(key in r["dev"][section] for r in members)}
    return result


def _initial_checks(root, trials):
    checks = []
    for seed in sorted({r["seed"] for r in trials}):
        members = [r for r in trials if r["seed"] == seed]
        f1 = [r for r in members if r["spec"]["kind"] == "f1"]
        if len({r["initial_sha256"] for r in f1}) > 1:
            raise ValueError("F1 paired initialization differs")
        for i, first in enumerate(members):
            for second in members[i + 1:]:
                a, b = first["spec"], second["spec"]
                if (a["kind"] != "transfer" or b["kind"] != "transfer"
                        or a["hidden"] != b["hidden"] or a["mirror"] != b["mirror"]
                        or {a["relations"], b["relations"]} != {"none", "both"}):
                    continue
                documents = []
                for trial in (first, second):
                    folder = (root / trial["path"]).parent
                    with gzip.open(folder / "curve-predictions/epoch0-dev.json.gz", "rt") as stream:
                        documents.append(json.load(stream))
                if documents[0]["ids"] != documents[1]["ids"]:
                    raise ValueError("initial function check dev membership differs")
                error = float(np.abs(np.asarray(documents[0]["probabilities"]) - np.asarray(documents[1]["probabilities"])).max())
                if error > 1e-6:
                    raise ValueError("P/PT initial functions differ")
                checks.append({"seed": seed, "conditions": [first["condition"], second["condition"]],
                               "rows": len(documents[0]["ids"]), "maximum_difference": error, "tolerance": 1e-6})
    return checks


def _config(root, protocol):
    protocol = protocol if protocol.is_absolute() else root / protocol
    cfg = committed_config(root, protocol); _bindings(root, cfg)
    settings = cfg["training"]
    if (cfg["seeds"] != [1729, 1730, 1731] or settings["learning_rate"] != .001
            or settings["batch_size"] != 64 or settings.get("threads", 2) != 2
            or settings["epochs"] != [0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64]
            or not cfg["conditions"] or len({c["name"] for c in cfg["conditions"]}) != len(cfg["conditions"])):
        raise ValueError("frozen training recipe differs")
    for c in cfg["conditions"]:
        if not isinstance(c["name"], str) or not c["name"] or Path(c["name"]).name != c["name"]:
            raise ValueError("invalid condition output name")
        _spec(c["spec"])
    audit = json.loads(_relative_path(root, cfg["inputs"]["audit"]["path"]).read_text())
    if audit.get("ready_for_training") is not True:
        raise ValueError("dataset verification failed")
    return cfg, protocol


def run(root, protocol):
    root = Path(root); cfg, protocol = _config(root, Path(protocol))
    manifest = json.loads(_relative_path(root, cfg["inputs"]["manifest"]["path"]).read_text())
    decisions = json.loads(_relative_path(root, cfg["inputs"]["decisions"]["path"]).read_text())
    output = _relative_path(root, cfg["output"]); output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    started = time.perf_counter(); deadline = started + cfg["limits"]["seconds"]
    batch_size = cfg.get("evaluation_batch_size", 128); portable_count = cfg.get("portable_validation_rows", 32)
    trials = []; datasets = {}
    for condition in cfg["conditions"]:
        split = condition["train_split"]
        if split not in datasets:
            datasets[split] = load(root, manifest, split)
    for seed in cfg["seeds"]:
        for condition in cfg["conditions"]:
            spec = _spec(condition["spec"]); rows = datasets[condition["train_split"]]
            ds = {s: decision_sets(rs, decisions) for s, rs in rows.items()}
            folder = output / (condition["name"] + "-seed" + str(seed)); folder.mkdir()
            curve_folder = folder / "curve-predictions"; curve_folder.mkdir()
            model = _initialize(spec, seed); initial = digest_state(model)
            data = {s: _tensors(rs, spec) for s, rs in rows.items()}; curve = []; best = None
            def observe(epoch, steps, seen):
                nonlocal best
                entry = {"epoch": epoch, "step": steps, "samples_seen": seen, "metrics": {}, "scores": {}}
                for split_name in ("train", "dev"):
                    p = probabilities(model, data[split_name][0], spec, batch_size, deadline=deadline)
                    measured = measure(rows[split_name], p, ds[split_name])
                    entry["scores"][split_name] = measured; entry["metrics"][split_name] = measured["metrics"]
                    _save_predictions(curve_folder / f"epoch{epoch}-{split_name}.json.gz", rows[split_name], p)
                curve.append(entry)
                metric = entry["metrics"]["dev"]["teacher_kl"]
                if best is None or metric < best["metric"]:
                    best = {"epoch": epoch, "step": steps, "metric": metric, "state": copy.deepcopy(model.state_dict())}
                write_json(folder / "curve.json", curve)
                if epoch == 0:
                    _initial_checks(root, trials + [{"seed": seed, "spec": spec, "condition": condition["name"],
                        "initial_sha256": initial, "path": (folder / "model.json").relative_to(root).as_posix()}])
            trained = fit_epochs(model, data["train"], [r["group_id"] for r in rows["train"]], cfg["training"], seed, observe)
            model.load_state_dict(best["state"]); model.eval(); selected = digest_state(model)
            results = {}; maximum = 0.; predictions = {}
            for split_name in ("train", "dev"):
                p = probabilities(model, data[split_name][0], spec, batch_size, independent=True, deadline=deadline)
                actual = probabilities(model, data[split_name][0], spec, batch_size, deadline=deadline)
                maximum = max(maximum, float(np.abs(p - actual).max())); predictions[split_name] = p
                results[split_name] = measure(rows[split_name], p, ds[split_name])
                _save_predictions(folder / (split_name + "-predictions.json.gz"), rows[split_name], p)
            if maximum > 1e-5:
                raise ValueError("full independent NumPy/Torch predictions differ")
            binding = {"protocol_sha256": sha256_file(protocol), "condition": condition["name"], "seed": seed, "step": best["step"]}
            torch.save({"schema": CHECKPOINT_SCHEMA, "spec": spec, "seed": seed, "condition": condition["name"],
                "train_split": condition["train_split"], "epoch": best["epoch"], "step": best["step"], "model": model.state_dict(),
                "protocol_sha256": sha256_file(protocol), "manifest_sha256": cfg["inputs"]["manifest"]["sha256"]}, folder / "selected.pt")
            _export(folder / "model.json", model, spec, binding)
            portable = _portable(folder / "model.json", spec, binding); export_error = 0.; portable_ids = {}
            for split_name in ("train", "dev"):
                indices = _portable_indices(rows[split_name], portable_count)
                portable_ids[split_name] = [rows[split_name][i]["id"] for i in indices]
                for i in indices:
                    if time.perf_counter() >= deadline:
                        raise TimeoutError("portable verification budget exceeded")
                    export_error = max(export_error, max(abs(a - b) for a, b in zip(portable.predict(rows[split_name][i]), predictions[split_name][i])))
            if export_error > 1e-5:
                raise ValueError("portable predictions differ")
            result = {"condition": condition["name"], "train_split": condition["train_split"], "spec": spec, "seed": seed,
                "selected_epoch": best["epoch"], "selected_step": best["step"], "initial_sha256": initial, "selected_sha256": selected,
                "parameters": sum(p.numel() for p in model.parameters()), "train_rows": len(rows["train"]), "dev_rows": len(rows["dev"]),
                "train_components": len({r["group_id"] for r in rows["train"]}), "dev_components": len({r["group_id"] for r in rows["dev"]}),
                "train_sha256": manifest["splits"][condition["train_split"]]["sha256"], "dev_sha256": manifest["splits"]["dev"]["sha256"],
                "protocol_sha256": sha256_file(protocol), "optimization_steps_this_run": trained["steps"],
                "optimization_samples_this_run": trained["samples_seen"], "order_sha256": trained["order_sha256"],
                "independent_forward_error": maximum, "export_error": export_error, "portable_validation_ids": portable_ids,
                "portable_validation_scope": "fixed metadata spread and strata endpoints; NumPy/Torch check covers every train/dev row",
                "path": (folder / "model.json").relative_to(root).as_posix(), "sha256": sha256_file(folder / "model.json"),
                "checkpoint_path": (folder / "selected.pt").relative_to(root).as_posix(), "checkpoint_sha256": sha256_file(folder / "selected.pt"), **results}
            result["files_sha256"] = {p.relative_to(folder).as_posix(): sha256_file(p) for p in sorted(folder.rglob("*")) if p.is_file()}
            write_json(folder / "result.json", result); trials.append(result)
            print("training", condition["name"], seed, "epoch", best["epoch"], "devKL", round(result["dev"]["metrics"]["teacher_kl"], 6), flush=True)
            del portable, model, data, predictions, best
            if sum(p.stat().st_size for p in output.rglob("*" ) if p.is_file()) > cfg["limits"]["artifact_bytes"]:
                raise ValueError("training storage budget exceeded")
    report = {**provenance(root, protocol), "schema": RESULT_SCHEMA, "trials": trials, "summary": _summary(trials),
        "optimization_steps": sum(r["optimization_steps_this_run"] for r in trials),
        "samples_seen": sum(r["optimization_samples_this_run"] for r in trials), "confirmation_opened": False,
        "elapsed_seconds": time.perf_counter() - started, "epochs": cfg["training"]["epochs"]}
    report["initial_function_checks"] = _initial_checks(root, trials)
    report["code_sha256"].update({p.relative_to(root).as_posix(): sha256_file(p) for p in sorted((root / "src/jungle_nnue/pikafish_transfer").glob("*.py"))})
    report["artifact_bytes"] = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    _bindings(root, cfg); write_json(output / "result.json", report)
    return report


def verify(root, protocol):
    """Restore once and independently rescore saved curves; never repeats optimization."""
    root = Path(root); cfg, protocol = _config(root, Path(protocol)); output = _relative_path(root, cfg["output"])
    destination = output / "verification.json"
    if destination.exists():
        raise ValueError("preserve existing verification")
    report = json.loads((output / "result.json").read_text())
    if report["schema"] != RESULT_SCHEMA or report["protocol_sha256"] != sha256_file(protocol) or report["confirmation_opened"]:
        raise ValueError("training report identity differs")
    for path, expected in report["code_sha256"].items():
        if sha256_file(root / path) != expected:
            raise ValueError("training source changed: " + path)
    expected = [(c["name"], seed) for seed in cfg["seeds"] for c in cfg["conditions"]]
    if [(r["condition"], r["seed"]) for r in report["trials"]] != expected:
        raise ValueError("complete trajectory inventory differs")
    manifest = json.loads(_relative_path(root, cfg["inputs"]["manifest"]["path"]).read_text())
    decisions = json.loads(_relative_path(root, cfg["inputs"]["decisions"]["path"]).read_text())
    maximum = 0.; vectors = curve_vectors = 0; batch_size = cfg.get("evaluation_batch_size", 128)
    started = time.perf_counter(); deadline = started + cfg["limits"].get("verification_seconds", cfg["limits"]["seconds"])
    torch.set_num_threads(2)
    for trial in report["trials"]:
        if time.perf_counter() >= deadline:
            raise TimeoutError("training verification budget exceeded")
        condition = next(c for c in cfg["conditions"] if c["name"] == trial["condition"])
        if trial["spec"] != _spec(condition["spec"]) or trial["train_split"] != condition["train_split"]:
            raise ValueError("trial condition differs")
        folder = (root / trial["path"]).parent
        for name, expected_hash in trial["files_sha256"].items():
            if sha256_file(folder / name) != expected_hash:
                raise ValueError("training artifact changed: " + name)
        if json.loads((folder / "result.json").read_text()) != trial:
            raise ValueError("trial report differs")
        rows = load(root, manifest, trial["train_split"]); ds = {s: decision_sets(rs, decisions) for s, rs in rows.items()}
        n = len(rows["train"]); curve = json.loads((folder / "curve.json").read_text())
        if [r["epoch"] for r in curve] != cfg["training"]["epochs"]:
            raise ValueError("checkpoint opportunities differ")
        exposure = _exposure(n, cfg["training"], trial["seed"])
        if (exposure["order_sha256"] != trial["order_sha256"]
                or exposure["steps"] != trial["optimization_steps_this_run"]
                or exposure["samples_seen"] != trial["optimization_samples_this_run"]):
            raise ValueError("optimizer exposure/order digest differs")
        for entry in curve:
            if entry["samples_seen"] != entry["epoch"] * n or entry["step"] != entry["epoch"] * math.ceil(n / cfg["training"]["batch_size"]):
                raise ValueError("curve exposure differs")
            for split_name in ("train", "dev"):
                p = _read_predictions(folder / "curve-predictions" / f"epoch{entry["epoch"]}-{split_name}.json.gz", rows[split_name])
                measured = measure(rows[split_name], p, ds[split_name])
                if measured != entry["scores"][split_name] or measured["metrics"] != entry["metrics"][split_name]:
                    raise ValueError("saved curve metric recomputation differs")
                curve_vectors += len(p)
        chosen = earliest_minimum(curve)
        if (chosen["epoch"], chosen["step"]) != (trial["selected_epoch"], trial["selected_step"]):
            raise ValueError("selected checkpoint differs")
        cp = torch.load(root / trial["checkpoint_path"], map_location="cpu", weights_only=True)
        if (cp["schema"] != CHECKPOINT_SCHEMA or cp["spec"] != trial["spec"] or cp["seed"] != trial["seed"]
                or cp["condition"] != trial["condition"] or cp["train_split"] != trial["train_split"]
                or cp["epoch"] != trial["selected_epoch"] or cp["step"] != trial["selected_step"]
                or cp["protocol_sha256"] != sha256_file(protocol) or cp["manifest_sha256"] != cfg["inputs"]["manifest"]["sha256"]):
            raise ValueError("checkpoint identity differs")
        model = _initialize(trial["spec"], trial["seed"])
        if digest_state(model) != trial["initial_sha256"]:
            raise ValueError("initial parameters differ")
        model.load_state_dict(cp["model"])
        if digest_state(model) != trial["selected_sha256"]:
            raise ValueError("selected checkpoint state differs")
        binding = {"protocol_sha256": sha256_file(protocol), "condition": trial["condition"], "seed": trial["seed"], "step": trial["selected_step"]}
        portable = _portable(root / trial["path"], trial["spec"], binding)
        for split_name in ("train", "dev"):
            saved = _read_predictions(folder / (split_name + "-predictions.json.gz"), rows[split_name])
            if measure(rows[split_name], saved, ds[split_name]) != trial[split_name]:
                raise ValueError("selected metric recomputation differs")
            if abs(chosen["metrics"][split_name]["teacher_kl"] - trial[split_name]["metrics"]["teacher_kl"]) > 1e-5:
                raise ValueError("selected curve and independent prediction differ")
            data = _tensors(rows[split_name], trial["spec"])
            actual = probabilities(model, data[0], trial["spec"], batch_size, independent=True, deadline=deadline)
            maximum = max(maximum, float(np.abs(actual - saved).max())); vectors += len(actual)
            expected_ids = [rows[split_name][i]["id"] for i in _portable_indices(rows[split_name], cfg.get("portable_validation_rows", 32))]
            if trial["portable_validation_ids"][split_name] != expected_ids:
                raise ValueError("portable validation membership differs")
            by_id = {r["id"]: i for i, r in enumerate(rows[split_name])}
            for identifier in expected_ids:
                if time.perf_counter() >= deadline:
                    raise TimeoutError("portable restore budget exceeded")
                i = by_id[identifier]
                if max(abs(a - b) for a, b in zip(portable.predict(rows[split_name][i]), saved[i])) > 1e-5:
                    raise ValueError("restored portable prediction differs")
        del model, portable, cp
    if maximum > 1e-10 or report["summary"] != _summary(report["trials"]):
        raise ValueError("restored prediction or aggregate differs")
    if report["initial_function_checks"] != _initial_checks(root, report["trials"]):
        raise ValueError("initial function evidence differs")
    # Same data/seed conditions must have identical index exposure; seeds are not data replicas.
    for seed in cfg["seeds"]:
        for split in {c["train_split"] for c in cfg["conditions"]}:
            paired = [r for r in report["trials"] if r["seed"] == seed and r["train_split"] == split]
            if len({r["order_sha256"] for r in paired}) != 1:
                raise ValueError("same-data condition order differs")
    result = {"schema": "jungle-leaf-transfer-training-verification-v1", "passed": True, "trials": len(report["trials"]),
        "prediction_vectors": vectors, "curve_prediction_vectors": curve_vectors, "maximum_restore_difference": maximum,
        "result_sha256": sha256_file(output / "result.json"), "optimization_repeated": False, "confirmation_opened": False}
    result["elapsed_seconds"] = time.perf_counter() - started
    write_json(destination, result); return result
