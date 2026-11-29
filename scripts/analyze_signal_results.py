#!/usr/bin/env python3
"""Summarize verified early-step evidence, without retraining or test access."""
import argparse
import gzip
import json
from pathlib import Path
import statistics

from verify_stability_results import calculate, digest, records
from jungle_nnue.stability_diagnostics import full_head, head_support


def analyze(run, dataset):
    result = json.loads((run / "result.json").read_text())
    verified = json.loads((run / "verification.json").read_text())
    if verified["result_sha256"] != digest(run / "result.json"):
        raise ValueError("verify the current results first")
    manifest = json.loads((dataset / "manifest.json").read_text())
    if digest(dataset / "manifest.json") != result["protocol"]["dataset_manifest_sha256"]:
        raise ValueError("dataset manifest changed")
    rows = {}
    for split in ("train", "dev"):
        path = dataset / (split + ".jsonl")
        if digest(path) != manifest["splits"][split]["sha256"]:
            raise ValueError("dataset split changed")
        rows[split] = records(path)
    rare = [int(h) for h, support in head_support(rows["train"]).items() if support["groups"] <= 10]
    heads = [full_head(r) for r in rows["dev"]]
    diagnostics = {}
    for t in result["trials"]:
        path = run / (t["model_id"] + "-seed" + str(t["seed"])) / "probabilities.jsonl.gz"
        if digest(path) != t["artifacts"][path.name]["sha256"]:
            raise ValueError("saved probabilities changed")
        with gzip.open(path, "rt") as stream:
            for line in stream:
                saved = json.loads(line)
                if saved["split"] != "dev":
                    continue
                _, d = calculate(rows["dev"], saved["probabilities"], heads, rare)
                expected = next(e for e in t["history"] if e["step"] == saved["step"])["metrics"]["dev"]["equal_group_cross_entropy"]
                if abs(d["equal_group_cross_entropy"] - expected) > 1e-8:
                    raise ValueError("contributions do not sum to the verified metric")
                diagnostics[t["model_id"], t["seed"], saved["step"]] = d
    models = {}
    for item in result["protocol"]["models"]:
        trials = [t for t in result["trials"] if t["model_id"] == item["id"]]
        curves = []
        for step in result["protocol"]["training"]["checkpoints"]:
            entries = [next(e for e in t["history"] if e["step"] == step) for t in trials]
            d = [diagnostics[item["id"], t["seed"], step] for t in trials]
            curves.append({"step": step,
                "metrics": {s: {k: statistics.mean(e["metrics"][s][k] for e in entries) for k in entries[0]["metrics"][s]} for s in ("train", "dev")},
                "probe": {k: statistics.mean(e["probe"][k] for e in entries) for k in entries[0]["probe"]},
                "last_update": {k: statistics.mean(e["last_update"][k] for e in entries) for k in entries[0]["last_update"]} if step else None,
                "dev_error_parts": {k: statistics.mean(e[k] for e in d) for k in ("rare_ce_contribution", "common_ce_contribution", "equal_group_confident_wrong_mass")}})
        selected = []
        for t in trials:
            e = next(e for e in t["history"] if e["step"] == t["dense_selected_step"])
            selected.append({"seed": t["seed"], "step": e["step"], "metrics": e["metrics"]})
        models[item["id"]] = {"selected": selected, "curves": curves}
    contrasts = []
    for family in ("single", "full"):
        left, right = models[family + "-gain80"]["selected"], models[family]["selected"]
        delta = [a["metrics"]["dev"]["equal_group_cross_entropy"] - b["metrics"]["dev"]["equal_group_cross_entropy"] for a, b in zip(left, right)]
        contrasts.append({"comparison": family + " gain80 minus gain1, dense selected",
                          "seed_differences": delta, "mean_difference": statistics.mean(delta)})
    return {"result_sha256": verified["result_sha256"], "training_provenance": result["provenance"],
            "analysis_code_sha256": digest(Path(__file__)), "summaries": result["summaries"], "models": models,
            "paired_development_contrasts": contrasts, "rare_heads_from_train": rare,
            "elapsed_trial_seconds": result["elapsed_trial_seconds"],
            "core_artifact_bytes": sum(p.stat().st_size for p in run.rglob("*") if p.is_file() and p.name != "analysis.json"),
            "scope": "Descriptive reused-dev results. Gradient/step units differ across architectures. Rare/common parts are post-hoc additive diagnostics. No test or new training."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.run, args.dataset), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
