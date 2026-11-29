"""First new-reserve evaluation with committed protocol and all frozen weights."""
import json
from pathlib import Path
import platform
import random
import statistics
import subprocess
import tempfile
import time

from .data.development import sha256_file
from .data.pikafish_reserve import read_split
from .holdout import assess
from .pikafish_inference import PikaCPU

MODEL_IDS = ("f1", "shared", "enemy", "both", "stage", "mirror", "combo_features",
             "combo_dual", "combo_product", "combo_tail", "combo_full", "f1_capacity", "context")


def difference(first, second):
    if not first or set(first) != set(second):
        raise ValueError("paired component sets differ")
    values = {g: first[g] - second[g] for g in sorted(first)}
    rng = random.Random(2631)
    samples = sorted(statistics.mean(rng.choices(list(values.values()), k=len(values))) for _ in range(2000))
    return {"mean_ce_difference": statistics.mean(values.values()), "group_differences": values,
            "bootstrap_percentile_95_interval": [samples[49], samples[1949]],
            "scope": "2000 component resamples of three-seed-averaged differences; conditional on fixed training and sampled source"}


def verify_sources(dataset, training, protocol_path, root):
    relative = protocol_path.resolve().relative_to(root.resolve()).as_posix()
    try:
        committed = subprocess.check_output(["git", "show", "HEAD:" + relative], cwd=root, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        raise ValueError("commit holdout protocol before inference") from error
    if committed != protocol_path.read_bytes() or subprocess.check_output(["git", "status", "--porcelain"], cwd=root):
        raise ValueError("holdout protocol must match HEAD and worktree must be clean")
    protocol = json.loads(committed)
    if (protocol["experiment_id"] != "pikafish-adaptation-holdout-v1"
            or protocol["seeds"] != [1729, 1730, 1731]
            or protocol["primary_metric"] != "equal_group_cross_entropy"
            or protocol["primary_comparisons"] != [["combo_full", "f1"], ["combo_full", "f1_capacity"]]
            or protocol["no_retraining_for_holdout"] is not True
            or protocol["bootstrap"] != {"resamples": 2000, "seed": 2631, "percentile_indices": [49, 1949]}
            or len(protocol["models"]) != 39
            or {(m["model_id"], m["seed"]) for m in protocol["models"]} != {(g, s) for g in MODEL_IDS for s in protocol["seeds"]}):
        raise ValueError("unexpected frozen evaluation protocol")
    if sha256_file(dataset / "manifest.json") != protocol["dataset_manifest_sha256"]:
        raise ValueError("reserved dataset changed")
    manifest = json.loads((dataset / "manifest.json").read_text())
    if (manifest["dataset_id"] != "pikafish-task-v1" or any(manifest["split_overlap"].values())
            or manifest["splits"]["test"] != protocol["test_split"]):
        raise ValueError("reserved identity or isolation changed")
    if sha256_file(training / "result.json") != protocol["training_result_sha256"]:
        raise ValueError("training result changed")
    source = json.loads((training / "result.json").read_text())
    if source["experiment_id"] != "pikafish-adaptation-v1" or source["test_file_opened"] is not False:
        raise ValueError("source training scope changed")
    trials = {t["id"]: t for t in source["trials"]}
    for item in protocol["models"]:
        identity = item["model_id"] + "-seed" + str(item["seed"])
        if item["run_path"] != identity:
            raise ValueError("unexpected frozen model path")
        folder = training / identity
        if (sha256_file(folder / "result.json") != item["result_sha256"]
                or sha256_file(folder / "model.json") != item["model_sha256"]
                or sha256_file(folder / "checkpoint.pt") != item["checkpoint_sha256"]
                or trials[identity]["result_sha256"] != item["result_sha256"]
                or trials[identity]["selected_epoch"] != item["selected_epoch"]):
            raise ValueError("frozen model identity changed")
    return protocol, manifest, source


def run_holdout(dataset: Path, training: Path, protocol_path: Path, output: Path, root: Path):
    started = time.perf_counter()
    if output.exists():
        raise ValueError("preserve existing first reserved evaluation")
    protocol, manifest, source = verify_sources(dataset, training, protocol_path, root)
    rows = read_split(dataset / "test.jsonl", protocol["test_split"])
    if len({r["group_id"] for r in rows}) != protocol["test_split"]["groups"]:
        raise ValueError("reserved component count differs")
    specs = {m["id"]: m["spec"] for m in source["protocol"]["models"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pika-holdout-", dir=output.parent) as directory:
        staging = Path(directory)
        trials = []
        for item in protocol["models"]:
            cpu = PikaCPU.load(training / item["run_path"] / "model.json")
            if cpu.spec != specs[item["model_id"]]:
                raise ValueError("frozen model specification differs")
            probabilities = [cpu.predict(row) for row in rows]
            metrics, groups = assess(rows, probabilities)
            path = staging / (item["run_path"] + "-test-predictions.jsonl")
            with path.open("w") as stream:
                for row, p in zip(rows, probabilities):
                    stream.write(json.dumps({"source": row["source"], "group_id": row["group_id"],
                        "target_wld": row["target_wld"], "weight": row["weight"], "cpu_wld": p},
                        separators=(",", ":"), allow_nan=False) + "\n")
            trials.append({**item, "metrics": metrics, "test_group_ce": groups,
                "prediction_file": path.name, "prediction_sha256": sha256_file(path)})
            print(item["run_path"], "test group CE", round(metrics["equal_group_cross_entropy"], 6), flush=True)
        aggregate, group_means = {}, {}
        for identity in MODEL_IDS:
            selected = [t for t in trials if t["model_id"] == identity]
            aggregate[identity] = {"seed_mean": {k: statistics.mean(t["metrics"][k] for t in selected) for k in selected[0]["metrics"]},
                "seed_group_ce_sample_std": statistics.stdev(t["metrics"]["equal_group_cross_entropy"] for t in selected)}
            group_means[identity] = {g: statistics.mean(t["test_group_ce"][g] for t in selected) for g in selected[0]["test_group_ce"]}
        comparisons = {"combo_full_minus_" + other: difference(group_means["combo_full"], group_means[other])
                       for other in ("f1", "f1_capacity")}
        baselines = {"uniform": [1/3] * 3, **source["training_priors"]}
        result = {"schema_version": 1, "experiment_id": protocol["experiment_id"], "protocol": protocol,
            "protocol_sha256": sha256_file(protocol_path), "trials": trials, "aggregate": aggregate,
            "primary_comparisons": comparisons,
            "full_combination_supports_both_controls": all(v["bootstrap_percentile_95_interval"][1] < 0 for v in comparisons.values()),
            "baselines": {k: assess(rows, [p] * len(rows))[0] for k, p in baselines.items()},
            "elapsed_seconds": time.perf_counter() - started,
            "environment": {"python": platform.python_version(), "platform": platform.platform(), "inference": "standard-library float64 CPU"},
            "provenance": {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                "git_dirty": False, "code_sha256": {name: sha256_file(root / name) for name in (
                    "src/jungle_nnue/pikafish_holdout.py", "src/jungle_nnue/pikafish_features.py",
                    "src/jungle_nnue/pikafish_inference.py", "src/jungle_nnue/data/pikafish_reserve.py",
                    "src/jungle_nnue/holdout.py", "src/jungle_nnue/features.py", "src/jungle_nnue/captures.py",
                    "src/jungle_nnue/accumulators.py", "scripts/evaluate_pikafish.py")}},
            "scope": "first new-source observation reserve, all dev-selected weights frozen; other ablations diagnostic; no retraining or playing-strength claim"}
        (staging / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        staging.rename(output)
    return result
