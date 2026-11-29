#!/usr/bin/env python3
"""Recompute saved predictions and provenance without loading a neural model."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jungle_nnue.data.development import sha256_file


def score(rows):
    group = defaultdict(list)
    loss, correct, brier, weights = [], [], [], []
    for r in rows:
        p, w, y = r["cpu_wld"], r["weight"], r["target_wld"].index(1)
        if len(p) != 3 or any(not math.isfinite(v) or v < 0 for v in p) or abs(sum(p) - 1) > 1e-6:
            raise ValueError("invalid saved probability")
        ce = -math.log(max(1e-12, p[y]))
        group[r["group_id"]].append((ce, w))
        loss.append(ce * w)
        correct.append(w * (max(range(3), key=lambda k: p[k]) == y))
        brier.append(w * math.fsum((p[k] - int(k == y)) ** 2 for k in range(3)))
        weights.append(w)
    mass = math.fsum(weights)
    groups = {g: math.fsum(v * w for v, w in entries) / math.fsum(w for _, w in entries) for g, entries in group.items()}
    return {"cross_entropy": math.fsum(loss) / mass, "accuracy": math.fsum(correct) / mass,
            "brier_sum_3_classes": math.fsum(brier) / mass,
            "equal_group_cross_entropy": statistics.mean(groups.values())}, groups


def load_predictions(path, expected):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != len(expected):
        raise ValueError("saved row count changed")
    for r, e in zip(rows, expected):
        if any(r[k] != e[k] for k in ("source", "group_id", "target_wld", "weight")):
            raise ValueError("saved prediction metadata differs from data")
    return rows


def verify(training, dataset, holdout=None):
    result = json.loads((training / "result.json").read_text())
    manifest = json.loads((dataset / "manifest.json").read_text())
    if sha256_file(dataset / "manifest.json") != result["provenance"]["dataset_manifest_sha256"]:
        raise ValueError("data manifest changed")
    maximum = 0.0
    def close(a, b, tolerance=1e-6):
        nonlocal maximum
        maximum = max(maximum, abs(a - b))
        if abs(a - b) > tolerance:
            raise ValueError("saved metric differs from independent recomputation")
    for path, digest in result["provenance"]["code_sha256"].items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError("training implementation changed")
    dev = [json.loads(line) for line in (dataset / "dev.jsonl").read_text().splitlines()]
    train = [json.loads(line) for line in (dataset / "train.jsonl").read_text().splitlines()]
    if sha256_file(dataset / "dev.jsonl") != manifest["splits"]["dev"]["sha256"]:
        raise ValueError("development rows changed")
    if sha256_file(dataset / "train.jsonl") != manifest["splits"]["train"]["sha256"]:
        raise ValueError("training rows changed")
    count, cpu_error = 0, 0.0
    for trial in result["trials"]:
        folder = training / trial["run_path"]
        if sha256_file(folder / "result.json") != trial["result_sha256"]:
            raise ValueError("trial record changed")
        record = json.loads((folder / "result.json").read_text())
        if {(r["epoch"], r["split"]) for r in record["history"]} != {(e, s) for e in range(21) for s in ("train", "dev")} or len(record["history"]) != 42:
            raise ValueError("fixed curve inventory changed")
        for name, info in record["artifacts"].items():
            if sha256_file(folder / name) != info["sha256"] or (folder / name).stat().st_size != info["bytes"]:
                raise ValueError("trial artifact changed")
        chosen = min((r for r in record["history"] if r["split"] == "dev"), key=lambda r: r["equal_group_cross_entropy"])
        if chosen["epoch"] != record["selected_epoch"] or record["selected_epoch"] != trial["selected_epoch"]:
            raise ValueError("selected state differs from earliest curve minimum")
        predictions = load_predictions(folder / "dev-predictions.jsonl", dev)
        computed, groups = score(predictions)
        for key, value in computed.items():
            close(value, record["final_metrics"]["dev"][key])
            close(value, trial["final_metrics"]["dev"][key])
        for g, value in groups.items():
            close(value, record["dev_group_ce"][g], 1e-10)
        probe = load_predictions(folder / "train-probe.jsonl", train[:256])
        trial_error = max(max(abs(a - b) for a, b in zip(r["cpu_wld"], r["torch_wld"])) for r in predictions + probe)
        cpu_error = max(cpu_error, trial_error)
        close(trial_error, record["verification"]["cpu_max_probability_error"], 1e-12)
        if trial_error > 1e-5:
            raise ValueError("independent CPU probabilities exceeded tolerance")
        if record["verification"]["restored_max_probability_error"] != 0:
            raise ValueError("checkpoint did not restore exactly")
        count += len(predictions)
    for name, aggregate in result["aggregate"].items():
        trials = [t for t in result["trials"] if t["model_id"] == name]
        for key, value in aggregate["dev_seed_mean"].items():
            close(statistics.mean(t["final_metrics"]["dev"][key] for t in trials), value, 1e-12)
    test_count = 0
    if holdout:
        evaluated = json.loads((holdout / "result.json").read_text())
        if sha256_file(training / "result.json") != evaluated["protocol"]["training_result_sha256"]:
            raise ValueError("frozen source changed")
        test = [json.loads(line) for line in (dataset / "test.jsonl").read_text().splitlines()]
        if sha256_file(dataset / "test.jsonl") != manifest["splits"]["test"]["sha256"]:
            raise ValueError("reserved rows changed")
        means = defaultdict(list)
        for trial in evaluated["trials"]:
            path = holdout / trial["prediction_file"]
            if sha256_file(path) != trial["prediction_sha256"]:
                raise ValueError("reserved prediction changed")
            rows = load_predictions(path, test)
            computed, groups = score(rows)
            for key, value in computed.items():
                close(value, trial["metrics"][key], 1e-10)
            for g, value in groups.items():
                close(value, trial["test_group_ce"][g], 1e-10)
            means[trial["model_id"]].append(groups)
            test_count += len(rows)
        average = {name: {g: statistics.mean(v[g] for v in sets) for g in sets[0]} for name, sets in means.items()}
        for name, aggregate in evaluated["aggregate"].items():
            selected = [t for t in evaluated["trials"] if t["model_id"] == name]
            for key, value in aggregate["seed_mean"].items():
                close(statistics.mean(t["metrics"][key] for t in selected), value, 1e-12)
        for name, comparison in evaluated["primary_comparisons"].items():
            reference = name.removeprefix("combo_full_minus_")
            values = [average["combo_full"][g] - average[reference][g] for g in sorted(average[reference])]
            rng = random.Random(2631)
            resamples = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(2000))
            close(statistics.mean(values), comparison["mean_ce_difference"], 1e-12)
            for actual, expected in zip((resamples[49], resamples[1949]), comparison["bootstrap_percentile_95_interval"]):
                close(actual, expected, 1e-12)
        for name, metrics in evaluated["baselines"].items():
            prior = [1/3] * 3 if name == "uniform" else result["training_priors"][name]
            computed, _ = score([{**r, "cpu_wld": prior} for r in test])
            for key, value in computed.items():
                close(value, metrics[key], 1e-10)
    return {"training_result_sha256": sha256_file(training / "result.json"),
        "holdout_result_sha256": sha256_file(holdout / "result.json") if holdout else None,
        "training_trials": len(result["trials"]), "dev_prediction_rows_recomputed": count,
        "test_prediction_rows_recomputed": test_count, "maximum_metric_difference": maximum,
        "maximum_cpu_torch_probability_difference": cpu_error,
        "scope": "saved predictions/curves/artifact identities independently recomputed; no model load, inference or training; test only after holdout argument"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("preserve existing verification report")
    report = verify(args.training, args.dataset, args.holdout)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(report)


if __name__ == "__main__":
    main()
