"""Predeclared small feature/capacity comparison on a development holdout."""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import tempfile
import time

from .data.development import sha256_file
from .features import F2_FEATURE_SCHEMA, FEATURE_LAYOUTS, FEATURE_SCHEMA, extract_features
from .training import read_split, run_training, validate_config, write_json


def prediction_metrics(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    weight = sum(row["weight"] for row in rows)
    ce = accuracy = brier = 0.0
    for row in rows:
        p, t, w = row["cpu_wld"], row["target_wld"], row["weight"]
        truth = t.index(1)
        ce -= w * math.log(max(1e-12, p[truth]))
        accuracy += w * (max(range(3), key=p.__getitem__) == truth)
        brier += w * sum((a-b)**2 for a, b in zip(p, t))
    return {"cross_entropy": ce / weight, "accuracy": accuracy / weight,
            "brier_sum_3_classes": brier / weight, "rows": len(rows), "weight_sum": weight}


def run_comparison(dataset: Path, protocol_path: Path, output: Path, root: Path) -> dict:
    started = time.perf_counter()
    if output.exists():
        raise ValueError("output already exists")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("schema_version") != 1 or not protocol["seeds"] or len(set(protocol["seeds"])) != len(protocol["seeds"]):
        raise ValueError("invalid comparison protocol/seeds")
    identifiers = [model["id"] for model in protocol["models"]]
    if set(identifiers) != {"f1-h64", "f2-h64", "f1-h128"} or len(identifiers) != 3:
        raise ValueError("development v1 requires the three declared feature/capacity groups")
    expected = {"f1-h64": (FEATURE_SCHEMA, 64), "f2-h64": (F2_FEATURE_SCHEMA, 64),
                "f1-h128": (FEATURE_SCHEMA, 128)}
    for group in protocol["models"]:
        if (group["feature_schema"], group["hidden"]) != expected[group["id"]]:
            raise ValueError("group semantics differ from development v1")
        for seed in protocol["seeds"]:
            validate_config({**protocol["training"], "seed": seed, "hidden": group["hidden"],
                             "feature_schema": group["feature_schema"], "run_id": group["id"]})
    manifest = json.loads((dataset / "manifest.json").read_text())
    if manifest["dataset_id"] != protocol["dataset_id"]:
        raise ValueError("dataset ID differs from comparison protocol")
    records = {split: read_split(dataset / (split + ".jsonl"), manifest["splits"][split])
               for split in ("train", "dev")}
    features = {split: [extract_features(row, F2_FEATURE_SCHEMA) for row in rows]
                for split, rows in records.items()}
    coverage = {}
    for split, values in features.items():
        active = {index for feature in values for index in feature.threat_ids}
        coverage[split] = {"rows_with_flags": sum(bool(feature.threat_ids) for feature in values),
                           "mean_flags": statistics.mean(len(feature.threat_ids) for feature in values),
                           "max_flags": max(len(feature.threat_ids) for feature in values),
                           "distinct_flag_indices": len(active)}
    train_flags = {index for feature in features["train"] for index in feature.threat_ids}
    dev_flags = {index for feature in features["dev"] for index in feature.threat_ids}
    coverage["dev_flag_indices_unseen_in_train"] = len(dev_flags - train_flags)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".jungle-comparison-", dir=output.parent) as directory:
        staging = Path(directory)
        write_json(staging / "protocol.json", protocol)
        trials = []
        for group in protocol["models"]:
            for seed in protocol["seeds"]:
                identity = group["id"] + "-seed" + str(seed)
                config = {**protocol["training"], "run_id": identity, "seed": seed,
                          "hidden": group["hidden"], "feature_schema": group["feature_schema"]}
                config_path = staging / (identity + "-config.json")
                write_json(config_path, config)
                result = run_training(dataset, config_path, staging / identity, root)
                predictions = [json.loads(line) for line in
                               (staging / identity / "dev-predictions.jsonl").read_text().splitlines()]
                independent = prediction_metrics(predictions)
                for name in ("cross_entropy", "accuracy", "brier_sum_3_classes"):
                    if abs(independent[name] - result["final_metrics"]["dev"][name]) > 1e-6:
                        raise ValueError("independent prediction metrics differ from trial report")
                subsets = {"has_potential_capture": [], "no_potential_capture": []}
                games = {}
                for row, feature, prediction in zip(records["dev"], features["dev"], predictions):
                    if prediction["source"] != row["source"]:
                        raise ValueError("prediction row identity changed")
                    name = "has_potential_capture" if feature.threat_ids else "no_potential_capture"
                    subsets[name].append(prediction)
                    games.setdefault(prediction["group_id"], []).append(prediction)
                trial = {"group": group["id"], "seed": seed, "run_path": identity,
                         "result_sha256": sha256_file(staging / identity / "result.json"),
                         "parameter_count": result["parameter_count"],
                         "final_metrics": result["final_metrics"],
                         "subsets": {name: prediction_metrics(values) for name, values in subsets.items()},
                         "dev_group_cross_entropy": {name: prediction_metrics(values)["cross_entropy"]
                                                    for name, values in sorted(games.items())},
                         "verification": result["verification"],
                         "cpu_inference_median_microseconds": statistics.median(result["timing"]["cpu_inference_microseconds_per_row_runs"])}
                trials.append(trial)
                print(identity, "dev CE", round(independent["cross_entropy"], 6), flush=True)
        aggregate = {}
        for identity in identifiers:
            selected = [trial for trial in trials if trial["group"] == identity]
            aggregate[identity] = {"parameter_count": selected[0]["parameter_count"],
                                  "dev_seed_mean": {}, "dev_seed_sample_std": {},
                                  "cpu_inference_median_microseconds": statistics.median(t["cpu_inference_median_microseconds"] for t in selected)}
            for metric in ("cross_entropy", "accuracy", "brier_sum_3_classes"):
                values = [trial["final_metrics"]["dev"][metric] for trial in selected]
                aggregate[identity]["dev_seed_mean"][metric] = statistics.mean(values)
                aggregate[identity]["dev_seed_sample_std"][metric] = statistics.stdev(values) if len(values) > 1 else None
        pairing = []
        for seed in protocol["seeds"]:
            selected = {trial["group"]: trial for trial in trials if trial["seed"] == seed}
            for reference in ("f1-h64", "f1-h128"):
                delta = {game: value - selected[reference]["dev_group_cross_entropy"][game]
                         for game, value in selected["f2-h64"]["dev_group_cross_entropy"].items()}
                pairing.append({"seed": seed, "f2_minus": reference,
                                "row_weighted_ce_difference": selected["f2-h64"]["final_metrics"]["dev"]["cross_entropy"] - selected[reference]["final_metrics"]["dev"]["cross_entropy"],
                                "equal_group_mean_ce_difference": statistics.mean(delta.values()),
                                "group_ce_differences": delta})
        extraction_timings = {}
        for schema in FEATURE_LAYOUTS:
            for row in records["dev"][:20]:
                extract_features(row, schema)
            runs = []
            for _ in range(5):
                tick = time.perf_counter()
                for row in records["dev"]:
                    extract_features(row, schema)
                runs.append((time.perf_counter() - tick) / len(records["dev"]) * 1e6)
            extraction_timings[schema] = runs
        report = {"schema_version": 1, "experiment_id": protocol["experiment_id"],
                  "protocol": protocol, "protocol_sha256": sha256_file(protocol_path),
                  "dataset_manifest_sha256": sha256_file(dataset / "manifest.json"),
                  "feature_coverage": coverage, "trials": trials, "aggregate": aggregate,
                  "paired_development_comparisons": pairing,
                  "feature_extraction_microseconds_per_row_runs": extraction_timings,
                  "code_sha256": {name: sha256_file(root / name) for name in ("src/jungle_nnue/comparison.py", "scripts/compare_features.py")},
                  "elapsed_seconds_excluding_process_import": time.perf_counter() - started,
                  "scope": "fixed 12-epoch development comparison, three seeds; 11 dev game groups; no formal test, significance or playing-strength claim"}
        write_json(staging / "result.json", report)
        if output.exists():
            raise ValueError("output appeared during comparison")
        staging.rename(output)
    return report
