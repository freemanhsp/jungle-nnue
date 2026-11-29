#!/usr/bin/env python3
"""Independently reaggregate saved train/dev evidence without loading any model."""
from collections import defaultdict
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jungle_nnue.stability_diagnostics import full_head, head_support, ordered_groups, row_order_sha256


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def calculate(rows, probabilities, heads, rare):
    if len(rows) != len(probabilities):
        raise ValueError("saved probability count differs")
    total_weight = sum(r["weight"] for r in rows)
    group_weight = defaultdict(float)
    for row in rows:
        group_weight[row["group_id"]] += row["weight"]
    ce = accuracy = brier = confidence = error = confident_wrong = 0.
    parts, mass = [0.] * 16, [0.] * 16
    for row, p, head in zip(rows, probabilities, heads):
        if len(p) != 3 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in p) or abs(sum(p) - 1) > 1e-6:
            raise ValueError("invalid saved probabilities")
        truth, weight = row["target_wld"].index(1), row["weight"]
        loss = -math.log(max(p[truth], 1e-12))
        correct = max(range(3), key=lambda i: p[i]) == truth
        ce += weight * loss
        accuracy += weight * correct
        brier += weight * sum((v - t) ** 2 for v, t in zip(p, row["target_wld"]))
        component_mass = weight / group_weight[row["group_id"]] / len(group_weight)
        parts[head] += component_mass * loss
        mass[head] += component_mass
        confidence += component_mass * max(p)
        error += component_mass * (not correct)
        confident_wrong += component_mass * (not correct and max(p) >= .9)
    score = {"cross_entropy": ce / total_weight, "accuracy": accuracy / total_weight,
             "brier_sum_3_classes": brier / total_weight, "equal_group_cross_entropy": sum(parts),
             "rows": len(rows), "weight_sum": total_weight, "groups": len(group_weight)}
    diagnostic = {"full_head_ce_contributions": parts, "full_head_group_mass": mass,
                  "rare_ce_contribution": sum(parts[h] for h in rare),
                  "common_ce_contribution": sum(parts[h] for h in range(16) if h not in rare),
                  "rare_group_mass": sum(mass[h] for h in rare), "equal_group_cross_entropy": sum(parts),
                  "equal_group_mean_confidence": confidence, "equal_group_error_rate": error,
                  "equal_group_confident_wrong_mass": confident_wrong}
    return score, diagnostic


def difference(a, b):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("evidence fields differ")
        return max((difference(a[k], b[k]) for k in a), default=0.)
    if isinstance(a, list):
        if len(a) != len(b):
            raise ValueError("evidence lengths differ")
        return max((difference(x, y) for x, y in zip(a, b)), default=0.)
    if isinstance(a, (int, float)):
        return abs(a - b)
    if a != b:
        raise ValueError("evidence values differ")
    return 0.


def verify(run, dataset, source, root=ROOT):
    result = json.loads((run / "result.json").read_text())
    protocol, provenance = result["protocol"], result["provenance"]
    maximum = 0.
    def check(a, b, tolerance=1e-6):
        nonlocal maximum
        delta = difference(a, b)
        maximum = max(maximum, delta)
        if delta > tolerance:
            raise ValueError(f"saved evidence differs: {delta}")
    if result["test_file_opened"] or result["experiment_id"] != "pikafish-stability-v1":
        raise ValueError("unexpected experiment boundary")
    if json.loads((run / "provenance.json").read_text()) != provenance:
        raise ValueError("run provenance changed")
    for name, value in provenance["code_sha256"].items():
        committed = subprocess.check_output(["git", "show", provenance["git_head"] + ":" + name], cwd=root)
        if hashlib.sha256(committed).hexdigest() != value:
            raise ValueError("training code does not match recorded commit")
    protocol_raw = subprocess.check_output(["git", "show", provenance["git_head"] + ":configs/experiments/pikafish-stability-v1.json"], cwd=root)
    if hashlib.sha256(protocol_raw).hexdigest() != provenance["protocol_sha256"] or json.loads(protocol_raw) != protocol:
        raise ValueError("protocol does not match training commit")
    if digest(dataset / "manifest.json") != protocol["dataset_manifest_sha256"] or digest(source / "result.json") != protocol["source_result_sha256"]:
        raise ValueError("bound source changed")
    manifest = json.loads((dataset / "manifest.json").read_text())
    rows = {}
    for split in ("train", "dev"):
        path = dataset / (split + ".jsonl")
        stats = manifest["splits"][split]
        if digest(path) != stats["sha256"] or path.stat().st_size != stats["bytes"]:
            raise ValueError("training/development split changed")
        rows[split] = records(path)
    dev_heads = [full_head(r) for r in rows["dev"]]
    rare = protocol["rare_heads"]
    ordered = ordered_groups(rows["train"], 2642)
    if protocol["nested_groups"] != {"small": ordered[:111], "medium": ordered[:223], "full": ordered}:
        raise ValueError("nested component selection changed")
    if rare != [int(h) for h, v in head_support(rows["train"]).items() if v["groups"] <= 10]:
        raise ValueError("train-only rare definition changed")
    for size, ids in protocol["nested_groups"].items():
        train = [r for r in rows["train"] if r["group_id"] in set(ids)]
        check(result["train_sizes"][size], {"rows": len(train), "groups": len(ids)}, 0.)
        for split, values in (("train", train), ("dev", rows["dev"])):
            for layout in ("jump_pair", "rat_jump_pair"):
                check(result["head_support"][size][split][layout], head_support(values, layout), 0.)
    expected = [f"{m['id']}-seed{s}" for m in protocol["models"] for s in protocol["seeds"]]
    if [t["id"] for t in result["trials"]] != expected or len(expected) != 60:
        raise ValueError("trial inventory incomplete")
    trajectory_count = cpu_count = 0
    replay_count = 0
    for trial in result["trials"]:
        folder = run / trial["run_path"]
        if digest(folder / "result.json") != trial["result_sha256"]:
            raise ValueError("trial result changed")
        saved = json.loads((folder / "result.json").read_text())
        item = next(m for m in protocol["models"] if m["id"] == trial["model_id"])
        if saved["provenance"] != provenance or saved["item"] != item or saved["test_file_opened"]:
            raise ValueError("trial protocol/provenance differs")
        check({k: saved[k] for k in ("model_id", "seed", "parameter_count", "selected_epoch", "final_metrics", "verification", "timing")},
              {k: trial[k] for k in ("model_id", "seed", "parameter_count", "selected_epoch", "final_metrics", "verification", "timing")}, 0.)
        for name, fingerprint in saved["artifacts"].items():
            path = folder / name
            if digest(path) != fingerprint["sha256"] or path.stat().st_size != fingerprint["bytes"]:
                raise ValueError("trial artifact changed")
        metadata = records(folder / "dev-metadata.jsonl")
        reference_metadata = [{k: r[k] for k in ("source", "group_id", "target_wld", "weight")} for r in rows["dev"]]
        if metadata != reference_metadata:
            raise ValueError("development row identity changed")
        selected_probabilities = None
        scores = []
        with gzip.open(folder / "dev-trajectory.jsonl.gz", "rt") as stream:
            header = json.loads(next(stream))
            if (header["schema"] != "jungle-stability-dev-trajectory-v1" or header["provenance"] != provenance
                    or header["dev_metadata_sha256"] != digest(folder / "dev-metadata.jsonl")
                    or header["dev_order_sha256"] != row_order_sha256(rows["dev"]) or header["rows"] != len(metadata)):
                raise ValueError("trajectory header binding differs")
            for epoch, line in enumerate(stream):
                record = json.loads(line)
                if record["epoch"] != epoch:
                    raise ValueError("trajectory epochs differ")
                p = record["probabilities"]
                score, diagnostic = calculate(metadata, p, dev_heads, rare)
                original = next(v for v in saved["history"] if v["epoch"] == epoch and v["split"] == "dev")
                check(score, {k: original[k] for k in score})
                check(diagnostic, saved["diagnostics"][str(epoch)])
                scores.append(score["equal_group_cross_entropy"])
                trajectory_count += len(p)
                if epoch == saved["selected_epoch"]:
                    selected_probabilities = p
        if len(scores) != 21 or min(range(len(scores)), key=scores.__getitem__) != saved["selected_epoch"]:
            raise ValueError("earliest minimum selection differs")
        selected = records(folder / "dev-predictions.jsonl")
        if [r["torch_wld"] for r in selected] != selected_probabilities:
            raise ValueError("selected prediction differs from trajectory")
        train_ids = set(protocol["nested_groups"][item["train_size"]])
        train = [r for r in rows["train"] if r["group_id"] in train_ids]
        if row_order_sha256(train) != saved["train_order_sha256"] or saved["dev_order_sha256"] != protocol["dev_order_sha256"]:
            raise ValueError("nested training order differs")
        for filename, reference in (("dev-predictions.jsonl", rows["dev"]), ("train-probe.jsonl", train[:256])):
            prediction = records(folder / filename)
            if len(prediction) != len(reference):
                raise ValueError("selected row count differs")
            for p, row in zip(prediction, reference):
                if any(p[k] != row[k] for k in ("source", "group_id", "target_wld", "weight")):
                    raise ValueError("selected row identity differs")
                if max(abs(a - b) for a, b in zip(p["torch_wld"], p["cpu_wld"])) > 1e-5:
                    raise ValueError("saved CPU comparison exceeds tolerance")
                cpu_count += 1
        score, _ = calculate(metadata, [p["cpu_wld"] for p in selected], dev_heads, rare)
        check(score, saved["final_metrics"]["dev"])
        if trial["model_id"] in ("i1-h64", "i16-h64"):
            name = "combo_tail" if trial["model_id"] == "i1-h64" else "combo_full"
            previous = json.loads((source / f"{name}-seed{trial['seed']}" / "result.json").read_text())
            check(saved["history"], previous["history"], 0.)
            replay_count += 1
    for binding in protocol["source_trials"]:
        for filename, value in binding["files"].items():
            if digest(source / binding["id"] / filename) != value:
                raise ValueError("reference/replay source changed")
    if len(result["reused_controls"]) != 6:
        raise ValueError("reference inventory incomplete")
    for control in result["reused_controls"]:
        previous = json.loads((source / control["id"] / "result.json").read_text())
        check(control["final_metrics"], previous["final_metrics"], 0.)
        saved_predictions = records(source / control["id"] / "dev-predictions.jsonl")
        if [{k: r[k] for k in ("source", "group_id", "target_wld", "weight")} for r in saved_predictions] != reference_metadata:
            raise ValueError("reference control evaluated on different dev")
        score, _ = calculate(metadata, [r["cpu_wld"] for r in saved_predictions], dev_heads, rare)
        check(score, control["final_metrics"]["dev"])
    for field, trials in (("aggregate", result["trials"]), ("reused_control_aggregate", result["reused_controls"])):
        for identity, aggregate in result[field].items():
            selected = [t for t in trials if t["model_id"] == identity]
            check(aggregate["dev_seed_mean"], {k: statistics.mean(t["final_metrics"]["dev"][k] for t in selected) for k in aggregate["dev_seed_mean"]}, 0.)
            check(aggregate["dev_group_ce_sample_std"], statistics.stdev(t["final_metrics"]["dev"]["equal_group_cross_entropy"] for t in selected), 0.)
            if aggregate["selected_epochs"] != [t["selected_epoch"] for t in selected]:
                raise ValueError("aggregate epochs differ")
    return {"schema_version": 1, "result_sha256": digest(run / "result.json"), "training_head": provenance["git_head"],
            "trials": 60, "trajectory_probability_vectors": trajectory_count, "selected_cpu_comparison_rows": cpu_count,
            "exact_legacy_replays": replay_count, "reused_controls": 6, "maximum_metric_difference": maximum,
            "test_file_opened": False, "model_inference_performed": False, "passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts/runs/pikafish-adaptation/v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.run, args.dataset, args.source)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
