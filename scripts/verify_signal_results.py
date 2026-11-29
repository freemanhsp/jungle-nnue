#!/usr/bin/env python3
"""Stdlib verification of every saved train/dev vector and paired controls."""
import argparse
import gzip
import json
from pathlib import Path
import statistics
import subprocess

from verify_stability_results import calculate, difference, digest, records

ROOT = Path(__file__).resolve().parents[1]


def verify(run, dataset):
    result = json.loads((run / "result.json").read_text())
    config, provenance = result["protocol"], result["provenance"]
    assert digest(dataset / "manifest.json") == config["dataset_manifest_sha256"] == provenance["dataset_manifest_sha256"]
    manifest = json.loads((dataset / "manifest.json").read_text())
    rows = {}
    for split in ("train", "dev"):
        assert digest(dataset / (split + ".jsonl")) == manifest["splits"][split]["sha256"]
        rows[split] = records(dataset / (split + ".jsonl"))
    for path, value in provenance["code_sha256"].items():
        assert digest(ROOT / path) == value
    import hashlib
    protocol_path = "configs/experiments/pikafish-signal-v1.json"
    committed = subprocess.check_output(["git", "show", provenance["git_head"] + ":" + protocol_path], cwd=ROOT)
    assert hashlib.sha256(committed).hexdigest() == provenance["protocol_sha256"]
    assert json.loads(committed) == config
    old = {}
    for reference in config["legacy_results"]:
        assert digest(ROOT / reference["path"]) == reference["sha256"]
        old[reference["model_id"], reference["seed"]] = json.loads((ROOT / reference["path"]).read_text())
    count = 0
    maximum = 0.
    assert len(result["trials"]) == len(config["models"]) * len(config["seeds"])
    for trial in result["trials"]:
        folder = run / (trial["model_id"] + "-seed" + str(trial["seed"]))
        assert json.loads((folder / "result.json").read_text()) == trial
        assert trial["provenance"] == provenance
        for name, meta in trial["artifacts"].items():
            assert digest(folder / name) == meta["sha256"]
            assert (folder / name).stat().st_size == meta["bytes"]
        history = {e["step"]: e for e in trial["history"]}
        assert list(history) == config["training"]["checkpoints"]
        seen = []
        with gzip.open(folder / "probabilities.jsonl.gz", "rt") as stream:
            for line in stream:
                saved = json.loads(line)
                step, split = saved["step"], saved["split"]
                score, _ = calculate(rows[split], saved["probabilities"], [0] * len(rows[split]), [])
                maximum = max(maximum, difference(score, history[step]["metrics"][split]))
                count += len(rows[split])
                seen.append((step, split))
        assert seen == [(s, split) for s in config["training"]["checkpoints"] for split in ("train", "dev")]
        for mode in ("dense", "coarse"):
            allowed = config["training"]["coarse_checkpoints"] if mode == "coarse" else list(history)
            selected = min(allowed, key=lambda s: history[s]["metrics"]["dev"]["equal_group_cross_entropy"])
            assert selected == trial[mode + "_selected_step"]
        assert trial["restored_max_probability_error"] == 0
        if trial["gain"] == 1:
            assert trial["legacy_max_metric_difference"] == 0
            item = next(m for m in config["models"] if m["id"] == trial["model_id"])
            prior = old[item["legacy_model_id"], trial["seed"]]
            for step in config["training"]["coarse_checkpoints"]:
                for split in ("train", "dev"):
                    reference = next(e for e in prior["history"] if e["epoch"] == step // 44 and e["split"] == split)
                    assert all(v == reference[k] for k, v in history[step]["metrics"][split].items())
    for family in ("single", "full"):
        for seed in config["seeds"]:
            pair = [r for r in result["trials"] if r["seed"] == seed and r["model_id"] in (family, family + "-gain80")]
            for key in ("initial_state_sha256", "minibatch_order_sha256", "probe_row_indices"):
                assert pair[0][key] == pair[1][key]
    for summary in result["summaries"]:
        subset = [r for r in result["trials"] if r["model_id"] == summary["model_id"]]
        for mode in ("dense", "coarse"):
            assert summary[mode + "_steps"] == [r[mode + "_selected_step"] for r in subset]
            mean = statistics.mean(next(e for e in r["history"] if e["step"] == r[mode + "_selected_step"])["metrics"]["dev"]["equal_group_cross_entropy"] for r in subset)
            assert mean == summary[mode + "_dev_group_ce"]
    assert maximum < 1e-8
    report = {"result_sha256": digest(run / "result.json"), "verified_probability_vectors": count,
              "maximum_metric_difference": maximum, "trials": len(result["trials"]),
              "paired_initializations_and_batch_orders_match": True, "test_files_opened": False,
              "scope": "All train/dev saved vectors, hashes, earliest selection and summaries. No inference or retraining."}
    (run / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    verify(args.run, args.dataset)
