"""Fixed train/dev inference comparisons, reusing existing models without training."""

from dataclasses import asdict
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

from .accumulators import DualViewAccumulator, SingleViewAccumulator, flip_board
from .data.development import sha256_file
from .data.transitions import collect_segments
from .features import FEATURE_SCHEMA, F2_FEATURE_SCHEMA, SHARED_FEATURE_SCHEMA, extract_features
from .inference import CPUModel

METHODS = ["full", "single_delta", "dual_full", "dual_delta"]


class FullRecompute:
    def __init__(self, model):
        self.model, self.frames = model, []

    def reset(self, record):
        self.frames = [record]

    def push(self, record):
        self.frames.append(record)

    def predict(self):
        return self.model.predict(self.frames[-1])

    def pop(self):
        self.frames.pop()


def methods(model) -> dict:
    return {"full": FullRecompute(model), "single_delta": SingleViewAccumulator(model),
            "dual_full": DualViewAccumulator(model, incremental=False),
            "dual_delta": DualViewAccumulator(model)}


def load_protocol(dataset: Path, screening: Path, path: Path, root: Path) -> tuple:
    relative = path.resolve().relative_to(root.resolve()).as_posix()
    try:
        committed = subprocess.check_output(["git", "show", "HEAD:"+relative], cwd=root, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        raise ValueError("commit the comparison protocol before execution") from error
    if committed != path.read_bytes() or subprocess.check_output(["git", "status", "--porcelain"], cwd=root):
        raise ValueError("protocol must match HEAD and the worktree must be clean")
    p = json.loads(committed)
    if (p["schema_version"] != 1 or p["experiment_id"] != "incremental-comparison-v1"
            or p["methods"] != METHODS or p["repeats"] != 3 or p["probability_tolerance"] != 1e-9
            or p["allowed_splits"] != ["train", "dev"] or p["no_training"] is not True):
        raise ValueError("unknown fixed comparison budget")
    if sha256_file(screening/"result.json") != p["screening_result_sha256"]:
        raise ValueError("source model comparison changed")
    source = json.loads((screening/"result.json").read_text())
    if source["experiment_id"] != "shared-relations-screening-v2":
        raise ValueError("unsupported model source")
    groups = {"f1-h64": (FEATURE_SCHEMA, 64), "flags-h64": (F2_FEATURE_SCHEMA, 64),
              "pairs-h64": (SHARED_FEATURE_SCHEMA, 64), "f1-h72": (FEATURE_SCHEMA, 72)}
    expected = {(g, s) for g in groups for s in (1729, 1730, 1731)}
    if len(p["models"]) != 12 or {(m["group"], m["seed"]) for m in p["models"]} != expected:
        raise ValueError("model groups or seeds differ")
    trials = {t["run_path"]: t for t in source["trials"]}
    for m in p["models"]:
        if (m["run_path"] != f"full/{m['group']}-seed{m['seed']}"
                or (m["feature_schema"], m["hidden"]) != groups[m["group"]]):
            raise ValueError("unexpected model path or architecture")
        folder = screening/m["run_path"]
        for name in ("model", "result"):
            if sha256_file(folder/(name+".json")) != m[name+"_sha256"]:
                raise ValueError("frozen model/result changed")
        if trials[m["run_path"]]["result_sha256"] != m["result_sha256"]:
            raise ValueError("model source identity differs")
    segments, data = collect_segments(dataset, p["dataset_manifest_sha256"])
    if data != p["transitions"]:
        raise ValueError("observed transition population changed")
    return p, segments, data


def verify_model(model: CPUModel, segments: list, tolerance: float, trace) -> dict:
    caches = {k: v for k, v in methods(model).items() if k != "full"}
    maximum = 0.0
    forward = roots = undo = branches = id_checks = 0
    updates = {name: [0, 0, 0] for name in METHODS}
    for segment in segments:
        rows = segment["rows"]
        snapshots = {name: [] for name in caches}
        references = []
        for cache in caches.values():
            cache.reset(rows[0])
        for step, row in enumerate(rows):
            reference = model.predict(row)
            references.append(reference)
            changes = {name: asdict(cache.push(row)) for name, cache in caches.items()} if step else {}
            predictions = {name: cache.predict() for name, cache in caches.items()}
            for name, cache in caches.items():
                error = max(abs(a-b) for a, b in zip(reference, predictions[name]))
                maximum = max(maximum, error)
                if error > tolerance:
                    raise ValueError("cached probabilities differ from full CPU inference")
                snapshots[name].append(cache.frame)
                if step:
                    forward += 1
                    for i, key in enumerate(("weight_rows", "piece_rows", "relation_rows")):
                        updates[name][i] += changes[name][key]
                else:
                    roots += 1
            frame = caches["dual_delta"].frame
            for side, board in enumerate((frame.board, flip_board(frame.board))):
                expected = extract_features({**row, "board": board}, model.feature_schema).active_ids
                if set(expected) != set(frame.indices[side]):
                    raise ValueError("fixed perspective indices disagree with full feature extraction")
                id_checks += 1
            if step:
                f = extract_features(row, model.feature_schema)
                updates["full"][0] += len(f.active_ids)
                updates["full"][1] += len(f.piece_ids)
                updates["full"][2] += len(f.threat_ids)
                trace.write(json.dumps({"split": segment["split"], "source": row["source"],
                    "reference_wld": reference, "cached_wld": predictions, "updates": changes},
                    separators=(",", ":"))+"\n")
        for name, cache in caches.items():
            for step in range(len(rows)-2, -1, -1):
                if cache.pop() is not snapshots[name][step]:
                    raise ValueError("undo did not restore the complete original frame")
                error = max(abs(a-b) for a, b in zip(cache.predict(), references[step]))
                maximum = max(maximum, error)
                undo += 1
                if error > tolerance:
                    raise ValueError("restored prediction differs")
            root = cache.frame
            cache.push(rows[1])
            error = max(abs(a-b) for a, b in zip(cache.predict(), references[1]))
            maximum = max(maximum, error)
            branches += 1
            if error > tolerance or cache.pop() is not root:
                raise ValueError("branch replay modified the saved root")
    count = sum(len(s["rows"])-1 for s in segments)
    return {"maximum_probability_error": maximum, "forward_vectors_compared": forward,
            "initial_vectors_compared": roots, "undo_vectors_compared": undo,
            "branch_vectors_compared": branches, "fixed_view_id_sets_checked": id_checks,
            "mean_weight_rows_per_transition": {name: {key: v/count for key, v in
                zip(("weight_rows", "piece_rows", "relation_rows"), values)} for name, values in updates.items()}}


def benchmark_model(model: CPUModel, segments: list, repeats: int) -> dict:
    timings = {name: [] for name in METHODS}
    count = sum(len(s["rows"])-1 for s in segments)
    for repeat in range(repeats):
        order = METHODS[repeat:]+METHODS[:repeat]
        for name in order:
            cache = methods(model)[name]
            init_ns = update_ns = output_ns = undo_ns = 0
            checksum = 0.0
            for segment in segments:
                now = time.perf_counter_ns()
                cache.reset(segment["rows"][0])
                init_ns += time.perf_counter_ns()-now
                for row in segment["rows"][1:]:
                    start = time.perf_counter_ns()
                    cache.push(row)
                    middle = time.perf_counter_ns()
                    probabilities = cache.predict()
                    end = time.perf_counter_ns()
                    update_ns += middle-start
                    output_ns += end-middle
                    checksum += probabilities[0]
                now = time.perf_counter_ns()
                for _ in segment["rows"][1:]:
                    cache.pop()
                undo_ns += time.perf_counter_ns()-now
            timings[name].append({"repeat": repeat, "order_index": order.index(name),
                "forward_microseconds_per_transition": (update_ns+output_ns)/count/1000,
                "maintenance_microseconds_per_transition": update_ns/count/1000,
                "prediction_microseconds_per_transition": output_ns/count/1000,
                "initialization_microseconds_per_segment": init_ns/len(segments)/1000,
                "undo_microseconds_per_transition": undo_ns/count/1000,
                "walk_with_initialization_and_undo_microseconds_per_transition": (init_ns+update_ns+output_ns+undo_ns)/count/1000,
                "probability_checksum": checksum})
    return {name: {"runs": runs, "median": {key: statistics.median(r[key] for r in runs)
              for key in runs[0] if key not in ("repeat", "order_index", "probability_checksum")}}
            for name, runs in timings.items()}


def run_comparison(dataset: Path, screening: Path, protocol_path: Path, output: Path, root: Path) -> dict:
    started = time.perf_counter()
    if output.exists():
        raise ValueError("output already exists; preserve previous comparisons")
    p, segments, data = load_protocol(dataset, screening, protocol_path, root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".jungle-incremental-", dir=output.parent) as directory:
        staging, trials = Path(directory), []
        for item in p["models"]:
            cpu = CPUModel.load(screening/item["run_path"]/"model.json")
            if cpu.feature_schema != item["feature_schema"] or cpu.hidden != item["hidden"]:
                raise ValueError("model architecture differs from protocol")
            identity = item["group"]+"-seed"+str(item["seed"])
            trace_path = staging/(identity+"-verification.jsonl")
            with trace_path.open("w", encoding="utf-8") as trace:
                verification = verify_model(cpu, segments, p["probability_tolerance"], trace)
            timing = benchmark_model(cpu, segments, p["repeats"])
            source = json.loads((screening/item["run_path"]/"result.json").read_text())
            trials.append({**item, "parameter_count": source["parameter_count"],
                "selected_epoch": source["selection"]["selected_epoch"],
                "verification": verification, "timing": timing,
                "trace_file": trace_path.name, "trace_sha256": sha256_file(trace_path)})
            print(identity, "verified; median forward us",
                  {name: round(timing[name]["median"]["forward_microseconds_per_transition"], 2) for name in METHODS}, flush=True)
        aggregate = {}
        for group in ("f1-h64", "flags-h64", "pairs-h64", "f1-h72"):
            chosen = [t for t in trials if t["group"] == group]
            aggregate[group] = {"parameter_count": chosen[0]["parameter_count"], "methods": {}}
            for method in METHODS:
                metrics = chosen[0]["timing"][method]["median"]
                aggregate[group]["methods"][method] = {
                    "median_across_seed_medians": {key: statistics.median(t["timing"][method]["median"][key] for t in chosen) for key in metrics},
                    "seed_median_min_max": {key: [min(t["timing"][method]["median"][key] for t in chosen),
                                                   max(t["timing"][method]["median"][key] for t in chosen)] for key in metrics},
                    "mean_weight_rows_per_transition": chosen[0]["verification"]["mean_weight_rows_per_transition"][method]}
        result = {"schema_version": 1, "experiment_id": p["experiment_id"], "protocol": p,
            "protocol_sha256": sha256_file(protocol_path), "data": data, "trials": trials, "aggregate": aggregate,
            "environment": {"python": sys.version, "platform": platform.platform(), "machine": platform.machine()},
            "provenance": {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                "git_dirty": False, "code_sha256": {name: sha256_file(root/name) for name in
                    ("src/jungle_nnue/accumulators.py", "src/jungle_nnue/data/transitions.py",
                     "src/jungle_nnue/incremental_comparison.py", "src/jungle_nnue/inference.py",
                     "src/jungle_nnue/features.py", "src/jungle_nnue/captures.py", "scripts/compare_incremental.py")}},
            "elapsed_seconds_excluding_import": time.perf_counter()-started,
            "scope": "train/dev arithmetic and Python cost only; full relation extraction, eager snapshot stacks; no new training/test inference, legal engine or playing-strength evidence"}
        (staging/"result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
        if output.exists():
            raise ValueError("output appeared during evaluation")
        staging.rename(output)
    return result
