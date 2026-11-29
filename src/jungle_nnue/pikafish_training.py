"""Fixed-budget feature/architecture comparisons, on approved train/dev only."""

from collections import Counter
import copy
import json
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

import torch

from .comparison import prediction_metrics
from .data.development import sha256_file
from .pikafish_features import extract_adapted
from .pikafish_inference import MODEL_SCHEMA, PikaCPU
from .pikafish_model import PikaNetwork, adapted_batch, load_model, parameter_count, save_model
from .screening import group_ce
from .training import equal_group_weights, metrics, read_split, weighted_loss, write_json

CODE_FILES = ["src/jungle_nnue/" + name + ".py" for name in
              ("pikafish_features", "pikafish_model", "pikafish_inference", "pikafish_training",
               "features", "captures", "accumulators", "training", "comparison", "screening")]
CODE_FILES.append("scripts/experiment_pikafish.py")


def committed_protocol(root: Path, path: Path) -> dict:
    relative = path.resolve().relative_to(root.resolve()).as_posix()
    try:
        raw = subprocess.check_output(["git", "show", "HEAD:" + relative], cwd=root, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        raise ValueError("commit the experiment protocol before running") from error
    if raw != path.read_bytes() or subprocess.check_output(["git", "status", "--porcelain"], cwd=root):
        raise ValueError("protocol must match HEAD and worktree must be clean")
    protocol = json.loads(raw)
    if (protocol["experiment_id"] != "pikafish-adaptation-v1" or protocol["seeds"] != [1729, 1730, 1731]
            or protocol["allowed_splits"] != ["train", "dev"]
            or protocol["training"] != {"epochs": 20, "batch_size": 256, "learning_rate": .003,
                "threads": 2, "evaluation_batch_size": 512, "cpu_probability_tolerance": 1e-5,
                "train_probe_rows": 256, "timing_rows": 128, "timing_repeats": 3}):
        raise ValueError("unknown fixed experiment budget")
    expected = {"f1", "shared", "enemy", "both", "stage", "mirror", "combo_features",
                "combo_dual", "combo_product", "combo_tail", "combo_full", "f1_capacity", "context"}
    if len(protocol["models"]) != len(expected) or {m["id"] for m in protocol["models"]} != expected:
        raise ValueError("model inventory differs from fixed comparisons")
    for model in protocol["models"]:
        if parameter_count(model["spec"]) != model["parameter_count"]:
            raise ValueError("fixed model capacity differs")
    return protocol


def evaluate(model, data, group_ids, batch_size):
    inputs, targets, weights = data
    model.eval()
    with torch.no_grad():
        predicted = torch.cat([model(*(v[start:start + batch_size] for v in inputs)).softmax(1)
                               for start in range(0, len(targets), batch_size)])
    return metrics(predicted, targets, weights, group_ids), predicted


def feature_coverage(rows: dict, spec: dict) -> dict:
    result, observed = {}, {}
    threshold = 4032 if spec["features"]["position_buckets"] else 1008
    for split, records in rows.items():
        features = [extract_adapted(r, spec["features"], 1 if spec["architecture"] == "single" else 2, spec["heads"])
                    for r in records]
        positions = {i for f in features for v in f.views for i in v if i < threshold}
        extras = {i for f in features for v in f.views for i in v if i >= threshold}
        observed[split] = positions | extras
        result[split] = {"distinct_position_ids": len(positions), "distinct_relation_ids": len(extras),
            "mean_active_ids_per_view": statistics.mean(len(v) for f in features for v in f.views),
            "maximum_active_ids_per_view": max(len(v) for f in features for v in f.views),
            "material_head_row_counts": dict(sorted(Counter(f.head for f in features).items()))}
    result["dev_active_ids_unseen_in_train"] = len(observed["dev"] - observed["train"])
    result["scope"] = "train/dev only; context control discards these board indices in forward"
    return result


def run_trial(rows: dict, item: dict, seed: int, settings: dict, output: Path, provenance: dict) -> dict:
    if output.exists():
        raise ValueError("preserve existing trial outputs")
    start = time.perf_counter()
    spec = item["spec"]
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    data = {name: (adapted_batch(records, spec),
                  torch.tensor([r["target_wld"] for r in records], dtype=torch.float32),
                  torch.tensor([r["weight"] for r in records], dtype=torch.float32)) for name, records in rows.items()}
    group_ids = {name: [r["group_id"] for r in records] for name, records in rows.items()}
    weights = equal_group_weights(data["train"][2], group_ids["train"])
    model = PikaNetwork(spec)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    history, best = [], None
    training_seconds = 0.0
    for epoch in range(settings["epochs"] + 1):
        if epoch:
            tick = time.perf_counter()
            model.train()
            order = torch.randperm(len(rows["train"]), generator=shuffle)
            for index in order.split(settings["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                loss = weighted_loss(model(*(v[index] for v in data["train"][0])), data["train"][1][index], weights[index], batch_mean=True)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite adapted training loss")
                loss.backward()
                optimizer.step()
            training_seconds += time.perf_counter() - tick
        for split in ("train", "dev"):
            score, _ = evaluate(model, data[split], group_ids[split], settings["evaluation_batch_size"])
            history.append({"epoch": epoch, "split": split, **score})
            if split == "dev" and (best is None or score["equal_group_cross_entropy"] < best["score"]):
                best = {"score": score["equal_group_cross_entropy"], "epoch": epoch,
                        "state": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict()),
                        "shuffle": shuffle.get_state().clone(), "rng": torch.get_rng_state().clone()}
    model.load_state_dict(best["state"])
    optimizer.load_state_dict(best["optimizer"])
    final = {split: evaluate(model, data[split], group_ids[split], settings["evaluation_batch_size"]) for split in rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pika-trial-", dir=output.parent) as directory:
        folder = Path(directory)
        save_model(folder / "checkpoint.pt", model, {"optimizer": optimizer.state_dict(), "epoch": best["epoch"],
            "shuffle_rng": best["shuffle"], "torch_rng": best["rng"], "provenance": provenance})
        restored, _ = load_model(folder / "checkpoint.pt")
        restored_probabilities = evaluate(restored, data["dev"], group_ids["dev"], settings["evaluation_batch_size"])[1]
        restoration_error = float((restored_probabilities - final["dev"][1]).abs().max())
        if restoration_error != 0:
            raise ValueError("restoring the adapted checkpoint changed predictions")
        document = {"schema": MODEL_SCHEMA, "spec": spec, "classes": ["win", "loss", "draw"],
                    "weights": {k: v.detach().tolist() for k, v in restored.state_dict().items()}, "provenance": provenance}
        write_json(folder / "model.json", document)
        cpu = PikaCPU(document)
        max_error = 0.0
        compared = 0
        for split in ("train", "dev"):
            indices = range(len(rows[split])) if split == "dev" else range(min(settings["train_probe_rows"], len(rows[split])))
            filename = "dev-predictions.jsonl" if split == "dev" else "train-probe.jsonl"
            with (folder / filename).open("w") as stream:
                for i in indices:
                    row, reference = rows[split][i], final[split][1][i].tolist()
                    predicted = cpu.predict(row)
                    max_error = max(max_error, max(abs(a - b) for a, b in zip(predicted, reference)))
                    compared += 1
                    stream.write(json.dumps({"source": row["source"], "group_id": row["group_id"],
                        "target_wld": row["target_wld"], "weight": row["weight"],
                        "torch_wld": reference, "cpu_wld": predicted}, separators=(",", ":"), allow_nan=False) + "\n")
        if max_error > settings["cpu_probability_tolerance"]:
            raise ValueError("adapted CPU probabilities exceeded fixed tolerance")
        predictions = [json.loads(s) for s in (folder / "dev-predictions.jsonl").read_text().splitlines()]
        independent = prediction_metrics(predictions)
        groups = group_ce(predictions)
        for key in ("cross_entropy", "accuracy", "brier_sum_3_classes"):
            if abs(independent[key] - final["dev"][0][key]) > 1e-6:
                raise ValueError("saved CPU development scores differ")
        if abs(statistics.mean(groups.values()) - final["dev"][0]["equal_group_cross_entropy"]) > 1e-6:
            raise ValueError("saved development component scores differ")
        timing_rows = rows["dev"][:settings["timing_rows"]]
        for row in timing_rows[:8]:
            cpu.predict(row)
        timings = []
        for _ in range(settings["timing_repeats"]):
            tick = time.perf_counter()
            for row in timing_rows:
                cpu.predict(row)
            timings.append((time.perf_counter() - tick) / len(timing_rows) * 1e6)
        result = {"schema_version": 1, "model_id": item["id"], "spec": spec, "seed": seed,
            "parameter_count": parameter_count(spec), "selected_epoch": best["epoch"], "history": history,
            "final_metrics": {k: v[0] for k, v in final.items()}, "dev_group_ce": groups,
            "verification": {"restored_max_probability_error": restoration_error, "cpu_max_probability_error": max_error,
                "compared_rows": compared, "scope": "all dev plus first 256 fixed-source-order train rows"},
            "timing": {"training_seconds": training_seconds, "cpu_microseconds_per_row_runs": timings,
                "timing_rows": len(timing_rows), "scope": "128 fixed-source-order dev rows; full feature and float64 Python inference; excludes loading/IO"},
            "provenance": provenance, "elapsed_seconds": time.perf_counter() - start,
            "artifacts": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in folder.iterdir()},
            "test_file_opened": False}
        write_json(folder / "result.json", result)
        folder.rename(output)
    return result


def run_experiment(dataset: Path, protocol_path: Path, output: Path, root: Path, resume=False) -> dict:
    started = time.perf_counter()
    protocol = committed_protocol(root, protocol_path)
    manifest_path = dataset / "manifest.json"
    if sha256_file(manifest_path) != protocol["dataset_manifest_sha256"]:
        raise ValueError("fixed training dataset changed")
    manifest = json.loads(manifest_path.read_text())
    rows = {name: read_split(dataset / (name + ".jsonl"), manifest["splits"][name]) for name in ("train", "dev")}
    provenance = {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "protocol_sha256": sha256_file(protocol_path), "dataset_manifest_sha256": sha256_file(manifest_path),
        "git_dirty": False, "code_sha256": {name: sha256_file(root / name) for name in CODE_FILES}}
    if output.exists():
        if not resume or (output / "result.json").exists() or json.loads((output / "provenance.json").read_text()) != provenance:
            raise ValueError("existing output cannot be resumed with different provenance")
    else:
        output.mkdir(parents=True)
        write_json(output / "provenance.json", provenance)
    torch.set_num_threads(protocol["training"]["threads"])
    torch.use_deterministic_algorithms(True)
    coverage, trials = {}, []
    for item in protocol["models"]:
        coverage[item["id"]] = feature_coverage(rows, item["spec"])
        for seed in protocol["seeds"]:
            identity = item["id"] + "-seed" + str(seed)
            folder = output / identity
            if folder.exists():
                result = json.loads((folder / "result.json").read_text())
                if result["provenance"] != provenance or result["spec"] != item["spec"] or result["seed"] != seed:
                    raise ValueError("saved trial cannot be reused")
                for name, fingerprint in result["artifacts"].items():
                    if sha256_file(folder / name) != fingerprint["sha256"]:
                        raise ValueError("saved trial artifact changed")
            else:
                result = run_trial(rows, item, seed, protocol["training"], folder, provenance)
            trials.append({"id": identity, "model_id": item["id"], "seed": seed, "run_path": identity,
                "result_sha256": sha256_file(folder / "result.json"),
                **{key: result[key] for key in ("parameter_count", "selected_epoch", "final_metrics", "dev_group_ce", "verification", "timing")}})
            print(identity, "epoch", result["selected_epoch"], "dev group CE", round(result["final_metrics"]["dev"]["equal_group_cross_entropy"], 6), flush=True)
    aggregate = {}
    for item in protocol["models"]:
        selected = [t for t in trials if t["model_id"] == item["id"]]
        aggregate[item["id"]] = {"parameter_count": item["parameter_count"],
            "dev_seed_mean": {key: statistics.mean(t["final_metrics"]["dev"][key] for t in selected)
                              for key in ("equal_group_cross_entropy", "cross_entropy", "accuracy", "brier_sum_3_classes")},
            "dev_group_ce_sample_std": statistics.stdev(t["final_metrics"]["dev"]["equal_group_cross_entropy"] for t in selected),
            "selected_epochs": [t["selected_epoch"] for t in selected],
            "cpu_median_microseconds": statistics.median(statistics.median(t["timing"]["cpu_microseconds_per_row_runs"]) for t in selected)}
    targets = torch.tensor([r["target_wld"] for r in rows["train"]])
    original = torch.tensor([r["weight"] for r in rows["train"]])
    group_weights = equal_group_weights(original, [r["group_id"] for r in rows["train"]])
    priors = {"training_row_prior": ((targets * original[:, None]).sum(0) / original.sum()).tolist(),
              "training_group_prior": ((targets * group_weights[:, None]).sum(0) / group_weights.sum()).tolist()}
    result = {"schema_version": 1, "experiment_id": protocol["experiment_id"], "protocol": protocol,
        "provenance": provenance, "feature_coverage": coverage, "trials": trials, "aggregate": aggregate,
        "training_priors": priors, "splits": {k: manifest["splits"][k] for k in rows},
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "platform": platform.platform(), "device": "cpu", "threads": torch.get_num_threads()},
        "elapsed_seconds": time.perf_counter() - started, "test_file_opened": False,
        "scope": "fixed development ablations; no playing-strength or production-model replication claim"}
    write_json(output / "result.json", result)
    return result
