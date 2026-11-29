"""Frozen, bounded train/dev diagnostics; never opens a reserved split."""
import copy
import gzip
import json
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

import torch

from .data.development import sha256_file
from .pikafish_training import CODE_FILES as LEGACY_CODE, evaluate
from .stability_diagnostics import head_contributions, head_support, nested_rows, ordered_groups, row_order_sha256
from .stability_inference import StabilityCPU
from .stability_model import StabilityNetwork, feature_batch, load_checkpoint, save_checkpoint
from .stability_spec import EXPORT_SCHEMA, parameter_count
from .training import equal_group_weights, read_split, weighted_loss, write_json

SETTINGS = {"epochs": 20, "batch_size": 256, "learning_rate": .003, "threads": 2,
            "evaluation_batch_size": 512, "cpu_probability_tolerance": 1e-5,
            "train_probe_rows": 256, "timing_rows": 128, "timing_repeats": 3}
CODE_FILES = LEGACY_CODE + ["src/jungle_nnue/" + n + ".py" for n in
                           ("stability_spec", "stability_model", "stability_inference", "stability_diagnostics", "stability_training")]
CODE_FILES += ["scripts/explore_stability.py", "scripts/verify_stability_results.py"]


def model_inventory():
    models = []
    def add(identity, hidden=64, layout="rat_jump_pair", mode="independent", decay=0., smooth=0., size="full"):
        spec = {"features": {"relations": "both", "position_buckets": True, "mirror": True},
                "hidden": hidden, "tail": 16, "head_layout": layout, "head_mode": mode}
        models.append({"id": identity, "spec": spec, "parameter_count": parameter_count(spec),
                       "optimizer": "AdamW" if decay else "Adam", "weight_decay": decay,
                       "label_smoothing": smooth, "train_size": size})
    for h in (16, 32, 64):
        for n, layout in ((1, "single"), (4, "jump_pair"), (16, "rat_jump_pair")):
            add(f"i{n}-h{h}", h, layout)
    for h in (32, 64):
        add(f"shared16-h{h}", h, mode="shared_residual")
    add("i1-h64-decay", layout="single", decay=.1)
    add("i16-h64-decay", decay=.1)
    add("i16-h64-smooth", smooth=.1)
    add("i16-h64-joint", decay=.1, smooth=.1)
    add("shared16-h64-joint", mode="shared_residual", decay=.1, smooth=.1)
    for size in ("small", "medium"):
        add("i16-h64-" + size, size=size)
        add("shared16-h64-joint-" + size, mode="shared_residual", decay=.1, smooth=.1, size=size)
    return models


def committed_protocol(root, path):
    relative = path.resolve().relative_to(root.resolve()).as_posix()
    try:
        raw = subprocess.check_output(["git", "show", "HEAD:" + relative], cwd=root, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        raise ValueError("commit protocol before running") from error
    if raw != path.read_bytes() or subprocess.check_output(["git", "status", "--porcelain"], cwd=root):
        raise ValueError("protocol must match HEAD and worktree must be clean")
    p = json.loads(raw)
    if (p["experiment_id"] != "pikafish-stability-v1" or p["allowed_splits"] != ["train", "dev"]
            or p["seeds"] != [1729, 1730, 1731] or p["training"] != SETTINGS
            or p["models"] != model_inventory() or p["nested_seed"] != 2642
            or p["rare_max_train_groups"] != 10):
        raise ValueError("fixed diagnostic inventory/budget differs")
    return p


def load_views(dataset, protocol):
    manifest_path = dataset / "manifest.json"
    if sha256_file(manifest_path) != protocol["dataset_manifest_sha256"]:
        raise ValueError("dataset manifest changed")
    manifest = json.loads(manifest_path.read_text())
    if manifest["dataset_id"] != protocol["dataset_id"]:
        raise ValueError("dataset identity changed")
    rows = {s: read_split(dataset / (s + ".jsonl"), manifest["splits"][s]) for s in ("train", "dev")}
    if {r["group_id"] for r in rows["train"]} & {r["group_id"] for r in rows["dev"]}:
        raise ValueError("train/dev component overlap")
    groups = ordered_groups(rows["train"], protocol["nested_seed"])
    if protocol["nested_groups"] != {"small": groups[:111], "medium": groups[:223], "full": groups}:
        raise ValueError("fixed nested training components changed")
    views = {name: {"train": nested_rows(rows["train"], ids), "dev": rows["dev"]}
             for name, ids in protocol["nested_groups"].items()}
    for name, v in views.items():
        if row_order_sha256(v["train"]) != protocol["train_order_sha256"][name]:
            raise ValueError("nested source order changed")
    if row_order_sha256(rows["dev"]) != protocol["dev_order_sha256"]:
        raise ValueError("development source order changed")
    support = head_support(rows["train"])
    rare = [int(h) for h, v in support.items() if v["groups"] <= protocol["rare_max_train_groups"]]
    if rare != protocol["rare_heads"]:
        raise ValueError("train-only rare head definition changed")
    return views, manifest


def bound_sources(source, protocol):
    if sha256_file(source / "result.json") != protocol["source_result_sha256"]:
        raise ValueError("previous development result changed")
    previous = json.loads((source / "result.json").read_text())
    controls, replays = [], {}
    expected = [f"{name}-seed{s}" for name in ("f1", "context", "combo_tail", "combo_full") for s in protocol["seeds"]]
    if [b["id"] for b in protocol["source_trials"]] != expected:
        raise ValueError("imported reference/replay inventory differs")
    for binding in protocol["source_trials"]:
        folder = source / binding["id"]
        for name, digest in binding["files"].items():
            if sha256_file(folder / name) != digest:
                raise ValueError("bound development source changed")
        saved = json.loads((folder / "result.json").read_text())
        matches = [t for t in previous["trials"] if t["id"] == binding["id"]]
        if len(matches) != 1 or matches[0]["result_sha256"] != binding["files"]["result.json"]:
            raise ValueError("source trial is not bound to aggregate")
        if saved["model_id"] in ("f1", "context"):
            controls.append({"id": binding["id"], "model_id": saved["model_id"], "seed": saved["seed"],
                             "selected_epoch": saved["selected_epoch"], "final_metrics": saved["final_metrics"],
                             "parameter_count": saved["parameter_count"], "files": binding["files"]})
        else:
            key = ("i1-h64" if saved["model_id"] == "combo_tail" else "i16-h64", saved["seed"])
            replays[key] = saved
    return controls, replays


def prepare_tensors(rows, spec):
    return {s: (feature_batch(r, spec), torch.tensor([v["target_wld"] for v in r], dtype=torch.float32),
                torch.tensor([v["weight"] for v in r], dtype=torch.float32)) for s, r in rows.items()}


def run_trial(rows, item, seed, settings, output, provenance, rare_heads, prepared=None, replay=None):
    if output.exists():
        raise ValueError("preserve existing trial")
    started = time.perf_counter()
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    data = prepared if prepared is not None else prepare_tensors(rows, item["spec"])
    groups = {s: [r["group_id"] for r in records] for s, records in rows.items()}
    weights = equal_group_weights(data["train"][2], groups["train"])
    # Avoid any extra arithmetic in the unregularized replay path.
    smooth = item["label_smoothing"]
    targets = data["train"][1] if not smooth else data["train"][1] * (1 - smooth) + smooth / 3
    model = StabilityNetwork(item["spec"])
    opt_class = torch.optim.AdamW if item["optimizer"] == "AdamW" else torch.optim.Adam
    optimizer = opt_class(model.parameters(), lr=settings["learning_rate"], weight_decay=item["weight_decay"])
    history, diagnostics, best = [], {}, None
    training_seconds = 0.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stability-", dir=output.parent) as temporary:
        folder = Path(temporary)
        with (folder / "dev-metadata.jsonl").open("w") as stream:
            for row in rows["dev"]:
                stream.write(json.dumps({k: row[k] for k in ("source", "group_id", "target_wld", "weight")}, separators=(",", ":")) + "\n")
        header = {"schema": "jungle-stability-dev-trajectory-v1", "rows": len(rows["dev"]),
                  "dev_metadata_sha256": sha256_file(folder / "dev-metadata.jsonl"),
                  "dev_order_sha256": row_order_sha256(rows["dev"]), "provenance": provenance}
        with gzip.open(folder / "dev-trajectory.jsonl.gz", "wt", compresslevel=6) as trajectory:
            trajectory.write(json.dumps(header, separators=(",", ":")) + "\n")
            for epoch in range(settings["epochs"] + 1):
                if epoch:
                    tick = time.perf_counter()
                    model.train()
                    order = torch.randperm(len(rows["train"]), generator=shuffle)
                    for index in order.split(settings["batch_size"]):
                        optimizer.zero_grad(set_to_none=True)
                        loss = weighted_loss(model(*(v[index] for v in data["train"][0])), targets[index], weights[index], batch_mean=True)
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite diagnostic loss")
                        loss.backward()
                        optimizer.step()
                    training_seconds += time.perf_counter() - tick
                for split in ("train", "dev"):
                    score, predicted = evaluate(model, data[split], groups[split], settings["evaluation_batch_size"])
                    history.append({"epoch": epoch, "split": split, **score})
                    if split == "dev":
                        probabilities = predicted.tolist()
                        trajectory.write(json.dumps({"epoch": epoch, "probabilities": probabilities}, separators=(",", ":"), allow_nan=False) + "\n")
                        diagnostics[str(epoch)] = head_contributions(rows["dev"], probabilities, rare_heads)
                        if best is None or score["equal_group_cross_entropy"] < best["score"]:
                            best = {"score": score["equal_group_cross_entropy"], "epoch": epoch,
                                    "state": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict()),
                                    "shuffle": shuffle.get_state().clone(), "rng": torch.get_rng_state().clone()}
        replay_error = None
        if replay is not None:
            if len(history) != len(replay["history"]):
                raise ValueError("replay history length differs")
            replay_error = max(abs(r[k] - old[k]) for r, old in zip(history, replay["history"])
                               for k in r if isinstance(r[k], (float, int)))
            if replay_error != 0 or best["epoch"] != replay["selected_epoch"]:
                raise ValueError(f"legacy replay changed: {replay_error}")
        model.load_state_dict(best["state"])
        optimizer.load_state_dict(best["optimizer"])
        final = {s: evaluate(model, data[s], groups[s], settings["evaluation_batch_size"]) for s in rows}
        save_checkpoint(folder / "checkpoint.pt", model, {"optimizer": optimizer.state_dict(), "epoch": best["epoch"],
                        "shuffle_rng": best["shuffle"], "torch_rng": best["rng"], "item": item, "seed": seed, "provenance": provenance})
        restored, _ = load_checkpoint(folder / "checkpoint.pt")
        restored_p = evaluate(restored, data["dev"], groups["dev"], settings["evaluation_batch_size"])[1]
        restoration_error = float((restored_p - final["dev"][1]).abs().max())
        if restoration_error != 0:
            raise ValueError("checkpoint restoration changed prediction")
        document = {"schema": EXPORT_SCHEMA, "spec": item["spec"], "classes": ["win", "loss", "draw"],
                    "weights": {k: v.detach().tolist() for k, v in restored.state_dict().items()}, "provenance": provenance}
        write_json(folder / "model.json", document)
        cpu = StabilityCPU(document)
        max_error = 0.
        compared = 0
        for split, name in (("train", "train-probe.jsonl"), ("dev", "dev-predictions.jsonl")):
            count = len(rows[split]) if split == "dev" else min(settings["train_probe_rows"], len(rows[split]))
            with (folder / name).open("w") as stream:
                for row, p in zip(rows[split][:count], final[split][1][:count].tolist()):
                    actual = cpu.predict(row)
                    max_error = max(max_error, max(abs(a - b) for a, b in zip(actual, p)))
                    compared += 1
                    stream.write(json.dumps({**{k: row[k] for k in ("source", "group_id", "target_wld", "weight")},
                                             "torch_wld": p, "cpu_wld": actual}, separators=(",", ":"), allow_nan=False) + "\n")
        if max_error > settings["cpu_probability_tolerance"]:
            raise ValueError("independent CPU probability tolerance exceeded")
        timing_rows = rows["dev"][:settings["timing_rows"]]
        for row in timing_rows:
            cpu.predict(row)
        timings = []
        for _ in range(settings["timing_repeats"]):
            tick = time.perf_counter()
            for row in timing_rows:
                cpu.predict(row)
            timings.append((time.perf_counter() - tick) / len(timing_rows) * 1e6)
        result = {"schema_version": 1, "model_id": item["id"], "item": item, "spec": item["spec"], "seed": seed,
                  "parameter_count": parameter_count(item["spec"]), "selected_epoch": best["epoch"],
                  "history": history, "diagnostics": diagnostics, "final_metrics": {s: p[0] for s, p in final.items()},
                  "verification": {"restored_max_probability_error": restoration_error, "cpu_max_probability_error": max_error,
                                   "compared_rows": compared, "legacy_history_max_error": replay_error},
                  "timing": {"training_seconds": training_seconds, "cpu_microseconds_per_row_runs": timings,
                             "timing_rows": len(timing_rows), "scope": "full standard-library features/inference; excludes loading/IO"},
                  "provenance": provenance, "train_order_sha256": row_order_sha256(rows["train"]),
                  "dev_order_sha256": row_order_sha256(rows["dev"]), "elapsed_seconds": time.perf_counter() - started,
                  "artifacts": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in folder.iterdir()},
                  "test_file_opened": False}
        write_json(folder / "result.json", result)
        folder.rename(output)
    return result


def aggregate_trials(trials):
    result = {}
    for identity in dict.fromkeys(t["model_id"] for t in trials):
        selected = [t for t in trials if t["model_id"] == identity]
        ce = [t["final_metrics"]["dev"]["equal_group_cross_entropy"] for t in selected]
        result[identity] = {"parameter_count": selected[0]["parameter_count"],
                            "dev_seed_mean": {k: statistics.mean(t["final_metrics"]["dev"][k] for t in selected)
                                              for k in ("equal_group_cross_entropy", "cross_entropy", "accuracy", "brier_sum_3_classes")},
                            "dev_group_ce_sample_std": statistics.stdev(ce),
                            "selected_epochs": [t["selected_epoch"] for t in selected]}
        if "timing" in selected[0]:
            result[identity]["cpu_median_microseconds"] = statistics.median(statistics.median(t["timing"]["cpu_microseconds_per_row_runs"]) for t in selected)
    return result


def run_experiment(dataset, source, protocol_path, output, root, resume=False):
    started = time.perf_counter()
    protocol = committed_protocol(root, protocol_path)
    views, manifest = load_views(dataset, protocol)
    controls, replays = bound_sources(source, protocol)
    provenance = {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                  "git_dirty": False, "protocol_sha256": sha256_file(protocol_path),
                  "dataset_manifest_sha256": protocol["dataset_manifest_sha256"],
                  "source_result_sha256": protocol["source_result_sha256"],
                  "code_sha256": {n: sha256_file(root / n) for n in CODE_FILES}}
    if output.exists():
        if not resume or (output / "result.json").exists() or json.loads((output / "provenance.json").read_text()) != provenance:
            raise ValueError("cannot resume output with different provenance")
    else:
        output.mkdir(parents=True)
        write_json(output / "provenance.json", provenance)
    torch.set_num_threads(protocol["training"]["threads"])
    torch.use_deterministic_algorithms(True)
    prepared = {size: prepare_tensors(rows, protocol["models"][0]["spec"]) for size, rows in views.items()}
    support = {size: {s: {layout: head_support(r, layout) for layout in ("jump_pair", "rat_jump_pair")}
                      for s, r in rows.items()} for size, rows in views.items()}
    trials = []
    for item in protocol["models"]:
        for seed in protocol["seeds"]:
            identity = f"{item['id']}-seed{seed}"
            folder = output / identity
            if folder.exists():
                trial = json.loads((folder / "result.json").read_text())
                if trial["provenance"] != provenance or trial["item"] != item or trial["seed"] != seed:
                    raise ValueError("saved trial has different provenance")
                for name, fingerprint in trial["artifacts"].items():
                    if sha256_file(folder / name) != fingerprint["sha256"]:
                        raise ValueError("saved trial artifact changed")
            else:
                trial = run_trial(views[item["train_size"]], item, seed, protocol["training"], folder, provenance,
                                  protocol["rare_heads"], prepared[item["train_size"]], replays.get((item["id"], seed)))
            trials.append({"id": identity, "run_path": identity, "result_sha256": sha256_file(folder / "result.json"),
                           **{k: trial[k] for k in ("model_id", "seed", "parameter_count", "selected_epoch", "final_metrics", "verification", "timing")}})
            print(f"{len(trials)}/60 {identity} epoch {trial['selected_epoch']} dev CE {trial['final_metrics']['dev']['equal_group_cross_entropy']:.6f}", flush=True)
    result = {"schema_version": 1, "experiment_id": protocol["experiment_id"], "protocol": protocol,
              "provenance": provenance, "trials": trials, "aggregate": aggregate_trials(trials),
              "reused_controls": controls, "reused_control_aggregate": aggregate_trials(controls), "head_support": support,
              "train_sizes": {s: {"rows": len(r["train"]), "groups": len(protocol["nested_groups"][s])} for s, r in views.items()},
              "splits": {s: manifest["splits"][s] for s in ("train", "dev")},
              "environment": {"python": platform.python_version(), "torch": str(torch.__version__), "platform": platform.platform(),
                              "device": "cpu", "threads": torch.get_num_threads()},
              "elapsed_seconds": time.perf_counter() - started, "test_file_opened": False,
              "scope": "development diagnosis on reused dev; no confirmatory inference, extrapolation, or chess-strength claim"}
    write_json(output / "result.json", result)
    return result
