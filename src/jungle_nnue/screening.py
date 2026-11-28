"""Bounded nested-data screening; no reserved-test model evaluation."""

from collections import defaultdict
import json
from pathlib import Path
import random
import shutil
import statistics
import tempfile
import time

from .comparison import prediction_metrics
from .data.development import sha256_file
from .features import FEATURE_SCHEMA, F2_FEATURE_SCHEMA, SHARED_FEATURE_SCHEMA, extract_features
from .training import read_split, run_training, validate_config, write_json


def training_view(dataset: Path, manifest: dict, level: str, output: Path) -> dict:
    """Copy only approved train/dev files; never open test.jsonl."""
    if level not in ("small", "full"):
        raise ValueError("unsupported training level")
    training = dict(manifest["small_train"] if level == "small" else manifest["splits"]["train"])
    dev = dict(manifest["splits"]["dev"])
    for stats in (training, dev):
        if stats["path"] not in ("small-train.jsonl", "train.jsonl", "dev.jsonl"):
            raise ValueError("unexpected view input path")
        path = dataset / stats["path"]
        if path.stat().st_size != stats["bytes"] or sha256_file(path) != stats["sha256"]:
            raise ValueError("view source differs from manifest")
    output.mkdir()
    shutil.copyfile(dataset / training["path"], output / "train.jsonl")
    shutil.copyfile(dataset / dev["path"], output / "dev.jsonl")
    training["path"] = "train.jsonl"
    view = {"schema_version": 2, "dataset_schema": manifest["dataset_schema"],
            "dataset_id": manifest["dataset_id"] + "-" + level, "config": manifest["config"],
            "split_overlap": manifest["split_overlap"], "splits": {"train": training, "dev": dev},
            "parent_manifest_sha256": sha256_file(dataset / "manifest.json"),
            "scope": "training view only; reserved test excluded"}
    write_json(output / "manifest.json", view)
    return view


def group_ce(predictions: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in predictions:
        groups[row["group_id"]].append(row)
    return {name: prediction_metrics(rows)["cross_entropy"] for name, rows in sorted(groups.items())}


def paired_groups(first: dict, second: dict, seed: int = 2630) -> dict:
    if set(first) != set(second) or not first:
        raise ValueError("paired groups must be identical and nonempty")
    differences = {group: first[group] - second[group] for group in first}
    values = list(differences.values())
    rng = random.Random(seed)
    samples = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return {"mean_ce_difference": statistics.mean(values), "group_differences": differences,
            "bootstrap_percentile_95_interval": [samples[49], samples[1949]],
            "bootstrap_scope": "2000 component resamples of seed-averaged paired differences; finite sample only"}


def run_screening(dataset: Path, protocol_path: Path, output: Path, root: Path) -> dict:
    started = time.perf_counter()
    if output.exists():
        raise ValueError("output already exists")
    protocol = json.loads(protocol_path.read_text())
    expected = {"f1-h64": (FEATURE_SCHEMA, 64), "flags-h64": (F2_FEATURE_SCHEMA, 64),
                "pairs-h64": (SHARED_FEATURE_SCHEMA, 64), "f1-h72": (FEATURE_SCHEMA, 72)}
    actual = {m["id"]: (m["feature_schema"], m["hidden"]) for m in protocol["models"]}
    training_settings = {"schema_version": 1, "epochs": 20, "batch_size": 256, "learning_rate": .003,
                         "threads": 2, "cpu_probability_tolerance": 1e-5,
                         "selection_metric": "equal_group_cross_entropy"}
    if protocol["experiment_id"] == "shared-relations-screening-v2":
        training_settings["loss_weighting"] = "equal_group"
    elif protocol["experiment_id"] != "shared-relations-screening-v1":
        raise ValueError("unknown fixed screening version")
    if (protocol["schema_version"] != 1 or actual != expected or len(protocol["models"]) != 4
            or protocol["levels"] != ["small", "full"] or protocol["seeds"] != [1729, 1730, 1731]
            or protocol["training"] != training_settings):
        raise ValueError("screening differs from declared groups/levels/seeds/selection")
    for group in protocol["models"]:
        validate_config({**protocol["training"], "run_id": group["id"], "seed": 1729,
                         "hidden": group["hidden"], "feature_schema": group["feature_schema"]})
    manifest = json.loads((dataset / "manifest.json").read_text())
    if manifest["dataset_id"] != protocol["dataset_id"] or any(manifest["split_overlap"].values()):
        raise ValueError("screening dataset differs or overlaps")
    dev = read_split(dataset / "dev.jsonl", manifest["splits"]["dev"])
    has_capture = [bool(extract_features(row, F2_FEATURE_SCHEMA).threat_ids) for row in dev]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".jungle-screening-", dir=output.parent) as directory:
        staging = Path(directory)
        write_json(staging / "protocol.json", protocol)
        trials, coverage = [], {}
        for level in protocol["levels"]:
            folder = staging / level
            folder.mkdir()
            view = training_view(dataset, manifest, level, folder / "dataset")
            train = read_split(folder / "dataset/train.jsonl", view["splits"]["train"])
            for group in protocol["models"]:
                schema = group["feature_schema"]
                train_ids = {i for row in train for i in extract_features(row, schema).threat_ids}
                dev_ids = {i for row in dev for i in extract_features(row, schema).threat_ids}
                coverage[level + "/" + group["id"]] = {"train_distinct_extra_ids": len(train_ids),
                    "dev_distinct_extra_ids": len(dev_ids), "dev_extra_ids_unseen_in_train": len(dev_ids - train_ids)}
                for seed in protocol["seeds"]:
                    identity = group["id"] + "-seed" + str(seed)
                    config_path = folder / (identity + "-config.json")
                    write_json(config_path, {**protocol["training"], "run_id": level + "-" + identity,
                        "seed": seed, "hidden": group["hidden"], "feature_schema": schema})
                    run = run_training(folder / "dataset", config_path, folder / identity, root)
                    predictions = [json.loads(line) for line in (folder / identity / "dev-predictions.jsonl").read_text().splitlines()]
                    per_group = group_ce(predictions)
                    independent = prediction_metrics(predictions)
                    if abs(statistics.mean(per_group.values()) - run["final_metrics"]["dev"]["equal_group_cross_entropy"]) > 1e-6:
                        raise ValueError("group metric disagrees with CPU predictions")
                    for metric in ("cross_entropy", "accuracy", "brier_sum_3_classes"):
                        if abs(independent[metric] - run["final_metrics"]["dev"][metric]) > 1e-6:
                            raise ValueError("row metric disagrees with CPU predictions")
                    if [p["source"] for p in predictions] != [r["source"] for r in dev]:
                        raise ValueError("dev row order/identity changed")
                    subsets = {"has_capture": [], "no_capture": [], "win": [], "loss": [], "draw": []}
                    for prediction, flag in zip(predictions, has_capture):
                        subsets["has_capture" if flag else "no_capture"].append(prediction)
                        subsets[("win", "loss", "draw")[prediction["target_wld"].index(1)]].append(prediction)
                    trials.append({"level": level, "group": group["id"], "seed": seed,
                        "run_path": level + "/" + identity, "result_sha256": sha256_file(folder / identity / "result.json"),
                        "parameter_count": run["parameter_count"], "selection": run["selection"],
                        "final_metrics": run["final_metrics"], "dev_group_ce": per_group,
                        "subsets": {k: prediction_metrics(v) for k, v in subsets.items()},
                        "verification": run["verification"],
                        "cpu_inference_median_microseconds": statistics.median(run["timing"]["cpu_inference_microseconds_per_row_runs"])})
                    print(level, identity, "selected epoch", run["selection"]["selected_epoch"],
                          "dev group CE", round(statistics.mean(per_group.values()), 6), flush=True)
        aggregate, pairing = {}, {}
        for level in protocol["levels"]:
            aggregate[level] = {}
            means = {}
            for group in expected:
                selected = [t for t in trials if t["level"] == level and t["group"] == group]
                metrics = selected[0]["final_metrics"]["dev"]
                aggregate[level][group] = {"parameter_count": selected[0]["parameter_count"],
                    "dev_seed_mean": {m: statistics.mean(t["final_metrics"]["dev"][m] for t in selected) for m in metrics},
                    "dev_seed_sample_std": {m: statistics.stdev(t["final_metrics"]["dev"][m] for t in selected) for m in metrics},
                    "selected_epochs": [t["selection"]["selected_epoch"] for t in selected],
                    "cpu_inference_median_microseconds": statistics.median(t["cpu_inference_median_microseconds"] for t in selected)}
                means[group] = {g: statistics.mean(t["dev_group_ce"][g] for t in selected) for g in selected[0]["dev_group_ce"]}
            pairing[level] = {"pairs_minus_" + group: paired_groups(means["pairs-h64"], means[group])
                              for group in ("f1-h64", "flags-h64", "f1-h72")}
        report = {"schema_version": 1, "experiment_id": protocol["experiment_id"],
            "protocol": protocol, "protocol_sha256": sha256_file(protocol_path),
            "dataset_manifest_sha256": sha256_file(dataset / "manifest.json"),
            "training_sizes": {"small": manifest["small_train"], "full": manifest["splits"]["train"]},
            "dev": manifest["splits"]["dev"], "feature_coverage": coverage, "trials": trials,
            "aggregate": aggregate, "paired_component_comparisons": pairing,
            "code_sha256": {name: sha256_file(root / name) for name in
                ("src/jungle_nnue/screening.py", "src/jungle_nnue/comparison.py", "scripts/screen_relations.py")},
            "elapsed_seconds_excluding_import": time.perf_counter() - started,
            "reserved_test_evaluated": False,
            "scope": "bounded development selection; no reserved-test, causal sharing, incremental or playing-strength claim"}
        write_json(staging / "result.json", report)
        if output.exists():
            raise ValueError("output appeared during screening")
        staging.rename(output)
    return report
