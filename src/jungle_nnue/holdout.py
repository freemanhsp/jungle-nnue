"""Standard-library evaluation bound to a committed protocol and frozen weights."""
from collections import defaultdict
import json
import math
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time

from .data.development import sha256_file
from .features import FEATURE_SCHEMA, SHARED_FEATURE_SCHEMA, F2_FEATURE_SCHEMA, extract_features
from .inference import CPUModel


def assess(rows: list[dict], probabilities: list) -> tuple[dict, dict]:
    if not rows or len(rows) != len(probabilities):
        raise ValueError("prediction and row counts differ")
    totals = defaultdict(lambda: [0.0, 0.0])
    ce = accuracy = brier = mass = 0.0
    for row, p in zip(rows, probabilities):
        if len(p) != 3 or any(not math.isfinite(v) or v < 0 for v in p) or abs(sum(p)-1) > 1e-6:
            raise ValueError("invalid probability vector")
        if (row["target_wld"] not in ([1, 0, 0], [0, 1, 0], [0, 0, 1])
                or not math.isfinite(row["weight"]) or row["weight"] <= 0):
            raise ValueError("unsupported target or weight")
        truth = row["target_wld"].index(1)
        loss, w = -math.log(max(1e-12, p[truth])), row["weight"]
        ce += loss * w
        accuracy += w * (max(range(3), key=p.__getitem__) == truth)
        brier += w * sum((v-t)**2 for v,t in zip(p,row["target_wld"]))
        mass += w
        totals[row["group_id"]][0] += loss * w
        totals[row["group_id"]][1] += w
    groups = {g: v/w for g,(v,w) in sorted(totals.items())}
    return {"cross_entropy": ce/mass, "accuracy": accuracy/mass, "brier_sum_3_classes": brier/mass,
            "equal_group_cross_entropy": statistics.mean(groups.values()), "rows": len(rows),
            "groups": len(groups), "weight_sum": mass}, groups


def paired_difference(first: dict, second: dict) -> dict:
    if set(first) != set(second) or not first:
        raise ValueError("paired holdout groups differ")
    values = {g: first[g]-second[g] for g in first}
    rng = random.Random(2630)
    samples = sorted(statistics.mean(rng.choices(list(values.values()), k=len(values))) for _ in range(2000))
    return {"mean_ce_difference": statistics.mean(values.values()), "group_differences": values,
            "bootstrap_percentile_95_interval": [samples[49],samples[1949]],
            "scope": "2000 component resamples of seed-averaged differences; conditional on fixed training and this sample"}


def verify_frozen_sources(dataset: Path, screening: Path, protocol_path: Path, root: Path) -> tuple:
    relative = protocol_path.resolve().relative_to(root.resolve()).as_posix()
    try:
        committed = subprocess.check_output(["git", "show", "HEAD:" + relative], cwd=root,
                                            stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        raise ValueError("holdout protocol must exist in the current Git commit") from error
    if committed != protocol_path.read_bytes():
        raise ValueError("holdout protocol differs from committed contents")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True):
        raise ValueError("commit all protocol/code changes before holdout evaluation")
    protocol = json.loads(committed)
    if (protocol["schema_version"] != 1 or protocol["experiment_id"] != "shared-relations-holdout-v1"
            or protocol["primary_metric"] != "equal_group_cross_entropy"
            or protocol["seeds"] != [1729,1730,1731]
            or protocol["no_retraining_for_holdout"] is not True
            or protocol["secondary_metrics"] != ["cross_entropy", "accuracy", "brier_sum_3_classes"]
            or protocol["diagnostic_subsets"] != ["has_capture", "no_capture", "win", "loss", "draw"]
            or protocol["baselines"] != ["uniform", "training_row_prior", "training_equal_group_prior"]
            or protocol["bootstrap"] != {"resamples": 2000, "seed": 2630,
                "unit": "component differences averaged across three seeds", "percentile_indices": [49, 1949]}):
        raise ValueError("unknown frozen holdout protocol")
    if sha256_file(dataset / "manifest.json") != protocol["dataset_manifest_sha256"]:
        raise ValueError("holdout dataset manifest changed")
    manifest = json.loads((dataset / "manifest.json").read_text())
    if (manifest["dataset_id"] != protocol["dataset_id"] or any(manifest["split_overlap"].values())
            or manifest["splits"]["test"] != protocol["test_split"]
            or protocol["test_split"]["path"] != "test.jsonl"):
        raise ValueError("test identity or isolation differs")
    if sha256_file(screening / "result.json") != protocol["screening_result_sha256"]:
        raise ValueError("source screening result changed")
    source = json.loads((screening / "result.json").read_text())
    if source["experiment_id"] != protocol["screening_experiment_id"] or source["reserved_test_evaluated"] is not False:
        raise ValueError("source screening scope differs")
    expected = {(g,s) for g in ("f1-h64","pairs-h64","f1-h72") for s in protocol["seeds"]}
    if len(protocol["models"]) != 9 or {(m["group"],m["seed"]) for m in protocol["models"]} != expected:
        raise ValueError("frozen model groups or seeds differ")
    trials = {t["run_path"]:t for t in source["trials"]}
    for item in protocol["models"]:
        if item["run_path"] != f"full/{item['group']}-seed{item['seed']}":
            raise ValueError("unexpected frozen run path")
        folder = screening / item["run_path"]
        if (sha256_file(folder / "result.json") != item["result_sha256"]
                or sha256_file(folder / "model.json") != item["model_sha256"]
                or sha256_file(folder / "checkpoint.pt") != item["checkpoint_sha256"]
                or trials[item["run_path"]]["result_sha256"] != item["result_sha256"]
                or trials[item["run_path"]]["selection"]["selected_epoch"] != item["selected_epoch"]):
            raise ValueError("selected weight/checkpoint identity changed")
    return protocol, manifest


def run_holdout(dataset: Path, screening: Path, protocol_path: Path, output: Path, root: Path) -> dict:
    started = time.perf_counter()
    if output.exists():
        raise ValueError("output already exists; preserve the first holdout result")
    protocol, manifest = verify_frozen_sources(dataset, screening, protocol_path, root)
    test = dataset / "test.jsonl"
    stats = protocol["test_split"]
    if test.stat().st_size != stats["bytes"] or sha256_file(test) != stats["sha256"]:
        raise ValueError("reserved test file changed")
    rows = [json.loads(line) for line in test.read_text().splitlines()]
    if len(rows) != stats["rows"] or len({r["group_id"] for r in rows}) != stats["groups"]:
        raise ValueError("test row or group count changed")
    for row in rows:
        extract_features(row)
        if row["target_wld"] not in ([1,0,0],[0,1,0],[0,0,1]) or not math.isfinite(row["weight"]) or row["weight"] <= 0:
            raise ValueError("unsupported test target or weight")
    flags = [bool(extract_features(row,F2_FEATURE_SCHEMA).threat_ids) for row in rows]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".jungle-holdout-",dir=output.parent) as directory:
        staging = Path(directory)
        trials = []
        for item in protocol["models"]:
            cpu = CPUModel.load(screening / item["run_path"] / "model.json")
            expected_schema = SHARED_FEATURE_SCHEMA if item["group"] == "pairs-h64" else FEATURE_SCHEMA
            if cpu.feature_schema != expected_schema or cpu.hidden != (72 if item["group"] == "f1-h72" else 64):
                raise ValueError("model schema differs from frozen group")
            p = [cpu.predict(row) for row in rows]
            metrics, groups = assess(rows,p)
            subsets = {}
            masks = {"has_capture":flags, "no_capture":[not v for v in flags]}
            masks.update({label:[r["target_wld"][k]==1 for r in rows] for k,label in enumerate(("win","loss","draw"))})
            for name, mask in masks.items():
                chosen_rows = [r for r,take in zip(rows,mask) if take]
                chosen_p = [v for v,take in zip(p,mask) if take]
                subsets[name] = assess(chosen_rows,chosen_p)[0] if chosen_rows else None
            identity = item["group"] + "-seed" + str(item["seed"])
            predictions = staging / (identity + "-test-predictions.jsonl")
            with predictions.open("w") as stream:
                for row,predicted in zip(rows,p):
                    stream.write(json.dumps({"source":row["source"],"group_id":row["group_id"],
                        "target_wld":row["target_wld"],"weight":row["weight"],"cpu_wld":predicted},
                        separators=(",",":"))+"\n")
            trials.append({**item,"metrics":metrics,"test_group_ce":groups,"subsets":subsets,
                           "prediction_file":predictions.name,"prediction_sha256":sha256_file(predictions)})
            print(identity,"test group CE",round(metrics["equal_group_cross_entropy"],6),flush=True)
        aggregate, means = {}, {}
        for group in ("f1-h64","pairs-h64","f1-h72"):
            selected = [t for t in trials if t["group"]==group]
            aggregate[group] = {"seed_mean":{m:statistics.mean(t["metrics"][m] for t in selected) for m in selected[0]["metrics"]},
                                "seed_sample_std":{m:statistics.stdev(t["metrics"][m] for t in selected) for m in selected[0]["metrics"]}}
            means[group] = {g:statistics.mean(t["test_group_ce"][g] for t in selected) for g in selected[0]["test_group_ce"]}
        reference = json.loads((screening / "full/f1-h64-seed1729/result.json").read_text())
        baselines = {"uniform":[1/3]*3, "training_row_prior":reference["training_prior_wld"],
                     "training_equal_group_prior":reference["optimization"]["prior_wld"]}
        result = {"schema_version":1,"experiment_id":protocol["experiment_id"],"protocol":protocol,
            "protocol_sha256":sha256_file(protocol_path),"test":stats,"trials":trials,
            "aggregate":aggregate,"paired_component_comparisons":{"pairs_minus_"+g:paired_difference(means["pairs-h64"],means[g]) for g in ("f1-h64","f1-h72")},
            "baselines":{name:assess(rows,[p]*len(rows))[0] for name,p in baselines.items()},
            "environment": {"python": sys.version, "platform": platform.platform(),
                "machine": platform.machine(), "inference": "standard-library CPU full sparse sum"},
            "elapsed_seconds_excluding_import": time.perf_counter() - started,
            "provenance":{"git_head":subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip(),
                "git_dirty":False,"code_sha256":{name:sha256_file(root/name) for name in
                ("src/jungle_nnue/holdout.py","src/jungle_nnue/features.py","src/jungle_nnue/captures.py",
                 "src/jungle_nnue/inference.py","scripts/evaluate_reserved.py")}},
            "scope":"first reserved observation holdout; protocol/weights frozen before inference; no retraining, optimal-value or playing-strength claim"}
        (staging / "result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
        if output.exists():
            raise ValueError("output appeared during evaluation")
        staging.rename(output)
    return result
