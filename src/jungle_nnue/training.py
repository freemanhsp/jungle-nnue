"""Bounded CPU development training with provenance and independent inference."""

from __future__ import annotations

from collections import defaultdict
import copy
import json
import math
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy
import torch

from .data.development import DATASET_SCHEMA, sha256_file
from .features import FEATURE_LAYOUTS, FEATURE_SCHEMA, RULES, extract_features
from .inference import CPUModel, MODEL_SCHEMAS
from .model import CHECKPOINT_SCHEMA, SparseNetwork, feature_batch, load_checkpoint


def write_json(path: Path, value: dict):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_config(config: dict):
    expected = {"schema_version", "run_id", "seed", "hidden", "epochs", "batch_size",
                "learning_rate", "threads", "cpu_probability_tolerance"}
    if not expected <= set(config) <= expected | {"feature_schema", "selection_metric", "loss_weighting"} or config["schema_version"] != 1:
        raise ValueError("unsupported training configuration")
    if "selection_metric" in config and config["selection_metric"] != "equal_group_cross_entropy":
        raise ValueError("unsupported development selection metric")
    if config.get("loss_weighting", "row") not in ("row", "equal_group"):
        raise ValueError("unsupported optimization weighting")
    if config.get("loss_weighting") == "equal_group" and config.get("selection_metric") != "equal_group_cross_entropy":
        raise ValueError("group optimization requires matching development selection")
    if config.get("feature_schema", FEATURE_SCHEMA) not in FEATURE_LAYOUTS:
        raise ValueError("unsupported training features")
    for key, lower, upper in (("hidden", 1, 4096), ("epochs", 1, 100), ("batch_size", 1, 65536),
                              ("threads", 1, 64), ("seed", 0, 2**32 - 1)):
        if type(config[key]) is not int or not lower <= config[key] <= upper:
            raise ValueError(f"invalid {key}")
    for key in ("learning_rate", "cpu_probability_tolerance"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"invalid {key}")


def read_split(path: Path, expected: dict) -> list[dict]:
    if (path.stat().st_size != expected["bytes"]
            or sha256_file(path) != expected["sha256"]):
        raise ValueError("dataset split differs from manifest")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows or len(rows) != expected["rows"]:
        raise ValueError("dataset row count differs from manifest")
    for row in rows:
        extract_features(row)
        if row["target_wld"] not in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
            raise ValueError("development targets must be hard W/L/D")
        if not math.isfinite(row["weight"]) or row["weight"] <= 0:
            raise ValueError("development weights must be positive and finite")
    return rows


def tensors(rows: list[dict], schema: str = FEATURE_SCHEMA) -> tuple:
    inputs = feature_batch([extract_features(row, schema) for row in rows])
    targets = torch.tensor([row["target_wld"] for row in rows], dtype=torch.float32)
    weights = torch.tensor([row["weight"] for row in rows], dtype=torch.float32)
    if not torch.isfinite(weights.sum()) or not torch.all(weights > 0):
        raise ValueError("weights cannot be represented in float32")
    return inputs, targets, weights


def weighted_loss(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor,
                  *, batch_mean: bool = False) -> torch.Tensor:
    rows = -(targets * logits.log_softmax(dim=1)).sum(dim=1)
    return (rows * weights).sum() / (len(weights) if batch_mean else weights.sum())


def equal_group_weights(weights: torch.Tensor, group_ids: list[str]) -> torch.Tensor:
    """Mean-one weights; every training component has identical total mass."""
    if len(group_ids) != len(weights) or not group_ids:
        raise ValueError("training group IDs differ from weights")
    totals = defaultdict(float)
    for group, value in zip(group_ids, weights.tolist()):
        totals[group] += value
    factors = torch.tensor([len(weights) / (len(totals) * totals[group]) for group in group_ids], dtype=weights.dtype)
    result = weights * factors
    if not torch.all(torch.isfinite(result)) or not torch.all(result > 0):
        raise ValueError("group weights cannot be represented")
    return result


def metrics(probabilities: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor,
            group_ids: list[str] | None = None) -> dict:
    # CE floor only affects deterministic baselines / extreme softmax underflow.
    ce = -(targets * probabilities.double().clamp_min(1e-12).log()).sum(dim=1)
    correct = (probabilities.argmax(dim=1) == targets.argmax(dim=1)).double()
    brier = ((probabilities.double() - targets) ** 2).sum(dim=1)
    weighted = weights.double()
    result = {"cross_entropy": float((ce * weighted).sum() / weighted.sum()),
            "accuracy": float((correct * weighted).sum() / weighted.sum()),
            "brier_sum_3_classes": float((brier * weighted).sum() / weighted.sum()),
            "rows": len(targets), "weight_sum": float(weighted.sum())}
    if group_ids is not None:
        if len(group_ids) != len(targets):
            raise ValueError("group count differs from predictions")
        totals = defaultdict(lambda: [0.0, 0.0])
        for group, value, weight in zip(group_ids, ce.tolist(), weighted.tolist()):
            totals[group][0] += value * weight
            totals[group][1] += weight
        result["equal_group_cross_entropy"] = sum(v / w for v, w in totals.values()) / len(totals)
        result["groups"] = len(totals)
    return result


def evaluate(model: SparseNetwork, data: tuple, group_ids: list[str] | None = None) -> tuple[dict, torch.Tensor]:
    inputs, targets, weights = data
    model.eval()
    with torch.no_grad():
        probabilities = model(*inputs).softmax(dim=1)
    return metrics(probabilities, targets, weights, group_ids), probabilities


def save_checkpoint(path: Path, model: SparseNetwork, optimizer: torch.optim.Optimizer,
                    config: dict, epoch: int, shuffle: torch.Generator, dataset_sha256: str):
    torch.save({"schema": CHECKPOINT_SCHEMA, "feature_schema": model.feature_schema,
                "config": config, "epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                "shuffle_rng": shuffle.get_state(), "dataset_manifest_sha256": dataset_sha256}, path)


def export_model(path: Path, model: SparseNetwork, provenance: dict):
    state = model.state_dict()
    names = {"pieces": "pieces.weight", "context": "context.weight",
             "hidden_bias": "hidden_bias", "output": "output.weight", "output_bias": "output.bias"}
    document = {"schema": MODEL_SCHEMAS[model.feature_schema], "feature_schema": model.feature_schema, "rules": RULES,
                "classes": ["win", "loss", "draw"], "hidden": model.hidden,
                "activation": "clip_0_1", "source_dtype": "float32",
                "weights": {name: state[key].detach().cpu().tolist() for name, key in names.items()},
                "provenance": provenance}
    CPUModel(document)  # Refuse malformed/nonfinite exports before writing.
    write_json(path, document)


def code_provenance(root: Path, config_path: Path) -> dict:
    def git(*args):
        result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    names = ["src/jungle_nnue/" + name + ".py"
             for name in ("features", "captures", "model", "training", "inference")]
    names += ["scripts/train_f1.py", "scripts/predict_f1.py", "pyproject.toml"]
    status = git("status", "--porcelain")
    return {"git_head": git("rev-parse", "HEAD"),
            "git_dirty": bool(status) if status is not None else None,
            "config_sha256": sha256_file(config_path),
            "code_sha256": {name: sha256_file(root / name) for name in names}}


def run_training(dataset: Path, config_path: Path, output: Path, root: Path) -> dict:
    started = time.perf_counter()
    if output.exists():
        raise ValueError("output already exists; use a new run directory")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    feature_schema = config.get("feature_schema", FEATURE_SCHEMA)
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["dataset_schema"] != DATASET_SCHEMA or manifest["config"]["profile"] != RULES
            or any(manifest["split_overlap"].values())):
        raise ValueError("unsupported or overlapping development dataset")
    rows = {}
    for name in ("train", "dev"):
        stats = manifest["splits"][name]
        if stats["path"] != name + ".jsonl":
            raise ValueError("unexpected split path")
        rows[name] = read_split(dataset / stats["path"], stats)
    dataset_sha256 = sha256_file(manifest_path)
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config["seed"])
    shuffle = torch.Generator().manual_seed(config["seed"])
    data = {name: tensors(records, feature_schema) for name, records in rows.items()}
    model = SparseNetwork(config["hidden"], feature_schema)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history = []
    selecting = "selection_metric" in config
    group_ids = {name: [row["group_id"] for row in records] for name, records in rows.items()} if selecting else {}
    best = None

    def consider(epoch, result):
        nonlocal best
        if selecting and (best is None or result[config["selection_metric"]] < best["score"]):
            best = {"score": result[config["selection_metric"]], "epoch": epoch,
                    "model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict()),
                    "torch_rng": torch.get_rng_state().clone(), "shuffle_rng": shuffle.get_state().clone()}

    for name in data:
        result, _ = evaluate(model, data[name], group_ids.get(name))
        history.append({"epoch": 0, "split": name, **result})
        if name == "dev":
            consider(0, result)
    training_seconds = 0.0
    inputs, targets, weights = data["train"]
    group_optimization = config.get("loss_weighting") == "equal_group"
    optimization_weights = equal_group_weights(weights, group_ids["train"]) if group_optimization else weights
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        step_started = time.perf_counter()
        order = torch.randperm(len(targets), generator=shuffle)
        for indices in order.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_loss(model(*(value[indices] for value in inputs)), targets[indices],
                                 optimization_weights[indices], batch_mean=group_optimization)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            optimizer.step()
        training_seconds += time.perf_counter() - step_started
        for name in data:
            result, _ = evaluate(model, data[name], group_ids.get(name))
            history.append({"epoch": epoch, "split": name, **result})
            if name == "dev":
                consider(epoch, result)
    last_epoch_metrics = {name: evaluate(model, split, group_ids.get(name))[0] for name, split in data.items()} if selecting else None
    checkpoint_epoch = config["epochs"]
    if best is not None:
        model.load_state_dict(best["model"])
        optimizer.load_state_dict(best["optimizer"])
        torch.set_rng_state(best["torch_rng"])
        shuffle.set_state(best["shuffle_rng"])
        checkpoint_epoch = best["epoch"]
    final = {name: evaluate(model, split, group_ids.get(name)) for name, split in data.items()}
    _, train_targets, train_weights = data["train"]
    prior = (train_targets * train_weights[:, None]).sum(dim=0) / train_weights.sum()
    draw = torch.tensor([0, 0, 1], dtype=torch.float32)
    baselines = {label: {name: metrics(prob.expand(len(split[1]), 3), split[1], split[2], group_ids.get(name))
                         for name, split in data.items()}
                 for label, prob in (("training_weighted_prior", prior), ("always_draw", draw))}
    if group_optimization:
        group_prior = (train_targets * optimization_weights[:, None]).sum(dim=0) / optimization_weights.sum()
        baselines["training_equal_group_prior"] = {name: metrics(group_prior.expand(len(split[1]), 3),
            split[1], split[2], group_ids.get(name)) for name, split in data.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".jungle-f1-", dir=output.parent) as temporary:
        staging = Path(temporary)
        checkpoint = staging / "checkpoint.pt"
        save_checkpoint(checkpoint, model, optimizer, config, checkpoint_epoch, shuffle, dataset_sha256)
        restored, saved = load_checkpoint(checkpoint)
        restored_error = max(float((evaluate(restored, data[name], group_ids.get(name))[1] - final[name][1]).abs().max())
                             for name in data)
        if restored_error != 0:
            raise ValueError("checkpoint restoration changed predictions")
        exported = staging / "model.json"
        export_model(exported, restored, {"checkpoint_sha256": sha256_file(checkpoint),
                                         "dataset_manifest_sha256": dataset_sha256,
                                         "epoch": saved["epoch"]})
        cpu = CPUModel.load(exported)
        maximum_error = 0.0
        for name, records in rows.items():
            with (staging / (name + "-predictions.jsonl")).open("w", encoding="utf-8") as stream:
                for row, reference in zip(records, final[name][1].tolist()):
                    predicted = cpu.predict(row)
                    error = max(abs(a - b) for a, b in zip(predicted, reference))
                    maximum_error = max(maximum_error, error)
                    stream.write(json.dumps({"source": row["source"], "group_id": row["group_id"],
                                             "target_wld": row["target_wld"], "weight": row["weight"],
                                             "torch_wld": reference, "cpu_wld": predicted},
                                            allow_nan=False, separators=(",", ":")) + "\n")
        if maximum_error > config["cpu_probability_tolerance"]:
            raise ValueError("independent CPU predictions exceeded tolerance")
        for row in rows["dev"][:20]:
            cpu.predict(row)
        timings = []
        for _ in range(5):
            tick = time.perf_counter()
            for row in rows["dev"]:
                cpu.predict(row)
            timings.append((time.perf_counter() - tick) / len(rows["dev"]) * 1e6)
        parameter_count = sum(p.numel() for p in model.parameters())
        report = {"schema_version": 1, "run_id": config["run_id"], "config": config,
                  "feature_schema": feature_schema, "model_schema": MODEL_SCHEMAS[feature_schema],
                  "dataset_id": manifest["dataset_id"], "dataset_manifest_sha256": dataset_sha256,
                  "splits": manifest["splits"], "parameter_count": parameter_count,
                  "float32_parameter_bytes": 4 * parameter_count,
                  "environment": {"python": platform.python_version(), "platform": platform.platform(),
                                  "machine": platform.machine(), "torch": str(torch.__version__),
                                  "numpy": numpy.__version__, "device": "cpu",
                                  "threads": torch.get_num_threads(), "deterministic_algorithms": True},
                  "provenance": code_provenance(root, config_path), "history": history,
                  "final_metrics": {name: result[0] for name, result in final.items()},
                  "baselines": baselines, "training_prior_wld": prior.tolist(),
                  "metric_convention": "row-weighted CE/accuracy/Brier; CE floor 1e-12; dev equal-group CE selects earliest minimum" if selecting else "row-weighted CE/accuracy/Brier; CE probability floor 1e-12; fixed last epoch",
                  "verification": {"checkpoint_max_probability_error": restored_error,
                                   "independent_cpu_max_probability_error": maximum_error,
                                   "compared_rows": sum(len(value) for value in rows.values())},
                  "timing": {"training_step_seconds": training_seconds,
                             "training_rows_per_second": len(targets) * config["epochs"] / training_seconds,
                             "cpu_inference_microseconds_per_row_runs": timings,
                             "cpu_inference_scope": "5 warmed dev passes, feature validation + Python float64 full sparse evaluation + softmax; excludes loading/IO",
                             "total_seconds_excluding_process_import": time.perf_counter() - started},
                  "artifacts": {path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
                                for path in sorted(staging.iterdir())},
                  "scope": "development loop only; no true incremental updates, search, quantization or playing-strength claim"}
        if selecting:
            report["selection"] = {"metric": config["selection_metric"], "selected_epoch": checkpoint_epoch,
                                   "maximum_epoch": config["epochs"], "selected_dev_score": best["score"],
                                   "rule": "include epoch0; strict improvement only; earliest minimum; no test access"}
            report["last_epoch_metrics"] = last_epoch_metrics
        if group_optimization:
            report["optimization"] = {"weighting": "equal_group", "weight_mean": float(optimization_weights.mean()),
                "weight_min": float(optimization_weights.min()), "weight_max": float(optimization_weights.max()),
                "prior_wld": group_prior.tolist(), "scope": "train-only group totals; mean weighted loss per uniform batch"}
        write_json(staging / "result.json", report)
        if output.exists():
            raise ValueError("output appeared during training")
        staging.rename(output)
    return report
