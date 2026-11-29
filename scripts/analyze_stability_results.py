#!/usr/bin/env python3
"""Derive descriptive curves/contrasts from verified saved results; no model loading."""
from collections import Counter, defaultdict
import argparse
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jungle_nnue.data.development import sha256_file
from jungle_nnue.stability_diagnostics import head_contributions


def constant_metrics(rows, prior, rare):
    weight = sum(r["weight"] for r in rows)
    diagnostic = head_contributions(rows, [prior] * len(rows), rare)
    return {"cross_entropy": -sum(r["weight"] * math.log(prior[r["target_wld"].index(1)]) for r in rows) / weight,
            "accuracy": sum(r["weight"] * (r["target_wld"].index(1) == max(range(3), key=prior.__getitem__)) for r in rows) / weight,
            "brier_sum_3_classes": sum(r["weight"] * sum((p - t) ** 2 for p, t in zip(prior, r["target_wld"])) for r in rows) / weight,
            "equal_group_cross_entropy": diagnostic["equal_group_cross_entropy"],
            "rows": len(rows), "weight_sum": weight, "groups": len({r["group_id"] for r in rows})}


def analyze(run, dataset):
    result = json.loads((run / "result.json").read_text())
    verified = json.loads((run / "verification.json").read_text())
    if not verified["passed"] or verified["result_sha256"] != sha256_file(run / "result.json"):
        raise ValueError("verify saved results before deriving analysis")
    protocol = result["protocol"]
    if sha256_file(dataset / "manifest.json") != protocol["dataset_manifest_sha256"]:
        raise ValueError("dataset changed")
    manifest = json.loads((dataset / "manifest.json").read_text())
    rows = {}
    for s in ("train", "dev"):
        path = dataset / (s + ".jsonl")
        if sha256_file(path) != manifest["splits"][s]["sha256"]:
            raise ValueError("train/dev source changed")
        rows[s] = [json.loads(line) for line in path.read_text().splitlines()]
    trials = {}
    for trial in result["trials"]:
        path = run / trial["run_path"] / "result.json"
        if sha256_file(path) != trial["result_sha256"]:
            raise ValueError("saved trial changed")
        trials[trial["id"]] = json.loads(path.read_text())
    scalar = ("equal_group_cross_entropy", "rare_ce_contribution", "common_ce_contribution", "rare_group_mass",
              "equal_group_mean_confidence", "equal_group_error_rate", "equal_group_confident_wrong_mass")
    models = {}
    for item in protocol["models"]:
        ts = [trials[f"{item['id']}-seed{s}"] for s in protocol["seeds"]]
        epochs = {str(e): {k: statistics.mean(t["diagnostics"][str(e)][k] for t in ts) for k in scalar} for e in (0, 1, 2, 5, 20)}
        selected = {k: statistics.mean(t["diagnostics"][str(t["selected_epoch"])][k] for t in ts) for k in scalar}
        train = {str(e): statistics.mean(next(r["equal_group_cross_entropy"] for r in t["history"] if r["epoch"] == e and r["split"] == "train") for t in ts) for e in (0, 1, 2, 5, 20)}
        models[item["id"]] = {"epochs": epochs, "selected": selected, "train_group_ce": train}
    pairs = [(f"i4-h{h}", f"i1-h{h}") for h in (16, 32, 64)] + [(f"i16-h{h}", f"i4-h{h}") for h in (16, 32, 64)]
    pairs += [("shared16-h64", "i16-h64"), ("shared16-h64", "i1-h64"), ("i1-h64-decay", "i1-h64"),
              ("i16-h64-decay", "i16-h64"), ("i16-h64-smooth", "i16-h64"), ("i16-h64-joint", "i16-h64"),
              ("shared16-h64-joint", "shared16-h64"), ("shared16-h64-joint", "i1-h64")]
    contrasts = []
    for left, right in pairs:
        differences = [trials[f"{left}-seed{s}"]["final_metrics"]["dev"]["equal_group_cross_entropy"] - trials[f"{right}-seed{s}"]["final_metrics"]["dev"]["equal_group_cross_entropy"] for s in protocol["seeds"]]
        contrasts.append({"left": left, "right": right, "per_seed_dev_ce_difference": differences, "mean": statistics.mean(differences)})
    baselines = {}
    for size, ids in protocol["nested_groups"].items():
        selected_ids = set(ids)
        train = [r for r in rows["train"] if r["group_id"] in selected_ids]
        totals = defaultdict(float)
        for r in train:
            totals[r["group_id"]] += r["weight"]
        rowprior = [sum(r["target_wld"][i] * r["weight"] for r in train) / sum(r["weight"] for r in train) for i in range(3)]
        groupprior = [sum(r["target_wld"][i] * r["weight"] / totals[r["group_id"]] for r in train) / len(totals) for i in range(3)]
        baselines[size] = {"targets": dict(Counter(("win", "loss", "draw")[r["target_wld"].index(1)] for r in train)),
                           "row_prior": rowprior, "group_prior": groupprior,
                           "row_prior_dev_metrics": constant_metrics(rows["dev"], rowprior, protocol["rare_heads"]),
                           "group_prior_dev_metrics": constant_metrics(rows["dev"], groupprior, protocol["rare_heads"]),
                           "updates_per_epoch": math.ceil(len(train) / protocol["training"]["batch_size"])}
    full = models["i16-h64"]["epochs"]
    changes = {}
    for e in ("1", "20"):
        changes[e] = {k: full[e][k] - full["0"][k] for k in ("equal_group_cross_entropy", "rare_ce_contribution", "common_ce_contribution")}
        for name in ("rare", "common"):
            changes[e][name + "_share_of_net_ce_growth"] = changes[e][name + "_ce_contribution"] / changes[e]["equal_group_cross_entropy"]
    curves = {str(e): [statistics.mean(trials[f"i16-h64-seed{s}"]["diagnostics"][str(e)]["full_head_ce_contributions"][h] for s in protocol["seeds"]) for h in range(16)] for e in (0, 1, 2, 5, 20)}
    return {"schema_version": 1, "result_sha256": verified["result_sha256"], "training_head": result["provenance"]["git_head"],
            "analysis_code_sha256": sha256_file(Path(__file__)), "model_diagnostics": models,
            "seed_paired_development_contrasts": contrasts, "baselines": baselines,
            "original_full_ce_growth": changes, "original_full_per_head_ce_contributions": curves,
            "dev_draw_constant_row_accuracy": sum(r["weight"] * r["target_wld"][2] for r in rows["dev"]) / sum(r["weight"] for r in rows["dev"]),
            "total_artifact_bytes": sum(p.stat().st_size for p in run.rglob("*") if p.is_file()),
            "scope": "Descriptive reused-dev diagnosis. Per-epoch schedule changes update count with train size; no confirmatory CI or beyond-data extrapolation."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.run, args.dataset), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
