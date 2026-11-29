"""Fixed early-step train/dev experiment; does not modify frozen trainers."""

import copy
import gzip
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time

import torch

from .data.development import sha256_file
from .pikafish_model import adapted_batch
from .pikafish_training import CODE_FILES, evaluate
from .signal_diagnostics import CHECKPOINT_SCHEMA, SignalNetwork, load_checkpoint, probe, rms, state_digest
from .stability_diagnostics import row_order_sha256
from .training import equal_group_weights, read_split, weighted_loss, write_json


def fit(model, data, groups, settings, seed, observe):
    """Observe after fixed update counts, without changing epoch minibatches."""
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    shuffle = torch.Generator().manual_seed(seed)
    inputs, targets, row_weights = data
    weights = equal_group_weights(row_weights, groups)
    order_hash = hashlib.sha256()
    steps = set(settings["checkpoints"])
    step = 0
    observe(0, None)
    while step < max(steps):
        order = torch.randperm(len(targets), generator=shuffle)
        for indices in order.split(settings["batch_size"]):
            if step == max(steps):
                break
            model.train()
            optimizer.zero_grad(set_to_none=True)
            batch = tuple(v[indices] for v in inputs)
            loss = weighted_loss(model(*batch), targets[indices], weights[indices], batch_mean=True)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite diagnostic loss")
            loss.backward()
            step += 1
            update = None
            if step in steps:
                active = torch.unique(batch[0][batch[1].bool()])
                before_piece = model.pieces.weight.detach()[active].clone()
                before_context = model.context.weight.detach().clone()
                update = {"piece_grad_rms_active_ids": rms(model.pieces.weight.grad[active]),
                          "context_grad_rms": rms(model.context.weight.grad),
                          "active_ids": len(active), "batch_rows": len(indices)}
            optimizer.step()
            order_hash.update(indices.numpy().tobytes())
            if update is not None:
                update.update(piece_update_rms_active_ids=rms(model.pieces.weight.detach()[active] - before_piece),
                              context_update_rms=rms(model.context.weight.detach() - before_context),
                              piece_before_rms_active_ids=rms(before_piece), context_before_rms=rms(before_context))
                observe(step, update)
    return order_hash.hexdigest()


def select(history, allowed=None):
    candidates = [r for r in history if allowed is None or r["step"] in allowed]
    return min(candidates, key=lambda r: r["metrics"]["dev"]["equal_group_cross_entropy"])["step"]


def run_trial(rows, item, seed, settings, folder, provenance, old):
    folder.mkdir()
    torch.manual_seed(seed)
    data = {s: (adapted_batch(r, item["spec"]),
                torch.tensor([v["target_wld"] for v in r], dtype=torch.float32),
                torch.tensor([v["weight"] for v in r], dtype=torch.float32)) for s, r in rows.items()}
    groups = {s: [v["group_id"] for v in r] for s, r in rows.items()}
    model = SignalNetwork(item["spec"], item["gain"])
    initial_hash = state_digest(model)
    probe_ids = torch.randperm(len(rows["train"]), generator=torch.Generator().manual_seed(settings["probe_seed"]))[:settings["probe_rows"]]
    probe_inputs = tuple(v[probe_ids] for v in data["train"][0])
    probe_weights = equal_group_weights(data["train"][2], groups["train"])[probe_ids]
    history, best = [], None
    tick = time.perf_counter()
    with gzip.open(folder / "probabilities.jsonl.gz", "wt", encoding="utf-8") as stream:
        def observe(step, update):
            nonlocal best
            entry = {"step": step, "metrics": {}, "last_update": update}
            for split in ("train", "dev"):
                score, predictions = evaluate(model, data[split], groups[split], settings["evaluation_batch_size"])
                entry["metrics"][split] = score
                stream.write(json.dumps({"step": step, "split": split, "probabilities": predictions.tolist()}, separators=(",", ":"), allow_nan=False) + "\n")
            entry["probe"] = probe(model, probe_inputs, data["train"][1][probe_ids], probe_weights)
            score = entry["metrics"]["dev"]["equal_group_cross_entropy"]
            if best is None or score < best["score"]:
                best = {"score": score, "step": step, "state": copy.deepcopy(model.state_dict())}
            history.append(entry)
        order_hash = fit(model, data["train"], groups["train"], settings, seed, observe)
    final_hash = state_digest(model)
    legacy_error = None
    if item["gain"] == 1:
        legacy_error = 0.0
        for entry in history:
            if entry["step"] in settings["coarse_checkpoints"]:
                for split in ("train", "dev"):
                    reference = next(r for r in old["history"] if r["epoch"] == entry["step"] // 44 and r["split"] == split)
                    legacy_error = max(legacy_error, max(abs(value - reference[k]) for k, value in entry["metrics"][split].items()))
        if legacy_error != 0:
            raise ValueError("early observations changed the legacy training trajectory")
    torch.save({"schema": CHECKPOINT_SCHEMA, "spec": item["spec"], "gain": item["gain"],
                "state": best["state"], "selected_step": best["step"], "provenance": provenance}, folder / "selected.pt")
    model.load_state_dict(best["state"])
    expected = evaluate(model, data["dev"], groups["dev"], settings["evaluation_batch_size"])[1]
    restored, _ = load_checkpoint(folder / "selected.pt")
    actual = evaluate(restored, data["dev"], groups["dev"], settings["evaluation_batch_size"])[1]
    error = float((expected - actual).abs().max())
    if error != 0:
        raise ValueError("diagnostic checkpoint did not restore exactly")
    result = {"model_id": item["id"], "seed": seed, "spec": item["spec"], "gain": item["gain"],
              "initial_state_sha256": initial_hash, "final_state_sha256": final_hash,
              "minibatch_order_sha256": order_hash, "probe_row_indices": probe_ids.tolist(),
              "history": history, "dense_selected_step": select(history),
              "coarse_selected_step": select(history, settings["coarse_checkpoints"]),
              "legacy_max_metric_difference": legacy_error, "restored_max_probability_error": error,
              "elapsed_seconds": time.perf_counter() - tick,
              "provenance": provenance, "artifacts": {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in folder.iterdir()}}
    write_json(folder / "result.json", result)
    return result


def run_experiment(dataset, protocol_path, output, root):
    relative = protocol_path.resolve().relative_to(root).as_posix()
    committed = subprocess.check_output(["git", "show", "HEAD:" + relative], cwd=root)
    if committed != protocol_path.read_bytes() or subprocess.check_output(["git", "status", "--porcelain"], cwd=root):
        raise ValueError("commit protocol/code and use a clean worktree")
    config = json.loads(committed)
    if config["experiment_id"] != "pikafish-signal-v1" or config["allowed_splits"] != ["train", "dev"]:
        raise ValueError("unknown diagnostic protocol")
    if sha256_file(dataset / "manifest.json") != config["dataset_manifest_sha256"]:
        raise ValueError("dataset manifest changed")
    manifest = json.loads((dataset / "manifest.json").read_text())
    rows = {s: read_split(dataset / (s + ".jsonl"), manifest["splits"][s]) for s in ("train", "dev")}
    if len(rows["train"]) != 11156 or config["training"]["batch_size"] != 256:
        raise ValueError("legacy epoch mapping requires 44 updates")
    source = {}
    for record in config["legacy_results"]:
        path = root / record["path"]
        if sha256_file(path) != record["sha256"]:
            raise ValueError("legacy result changed")
        source[record["model_id"], record["seed"]] = json.loads(path.read_text())
    code_files = sorted(set(CODE_FILES + ["src/jungle_nnue/" + s + ".py" for s in
                         ("signal_diagnostics", "signal_training", "stability_diagnostics", "stability_spec")] +
                         ["scripts/explore_signal.py", "scripts/verify_signal_results.py",
                          "scripts/verify_stability_results.py", "src/jungle_nnue/data/development.py"]))
    provenance = {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                  "git_dirty": False, "protocol_sha256": sha256_file(protocol_path),
                  "dataset_manifest_sha256": sha256_file(dataset / "manifest.json"),
                  "code_sha256": {p: sha256_file(root / p) for p in code_files},
                  "row_order_sha256": {s: row_order_sha256(r) for s, r in rows.items()}}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "provenance.json", provenance)
    torch.set_num_threads(config["training"]["threads"])
    torch.use_deterministic_algorithms(True)
    trials, summaries = [], []
    for item in config["models"]:
        for seed in config["seeds"]:
            result = run_trial(rows, item, seed, config["training"], output / (item["id"] + "-seed" + str(seed)),
                               provenance, source[item["legacy_model_id"], seed])
            trials.append(result)
            print(item["id"], seed, "best step", result["dense_selected_step"], flush=True)
        subset = [r for r in trials if r["model_id"] == item["id"]]
        summary = {"model_id": item["id"]}
        for mode in ("dense", "coarse"):
            selected = [next(e for e in r["history"] if e["step"] == r[mode + "_selected_step"]) for r in subset]
            summary[mode + "_steps"] = [r[mode + "_selected_step"] for r in subset]
            summary[mode + "_dev_group_ce"] = statistics.mean(e["metrics"]["dev"]["equal_group_cross_entropy"] for e in selected)
        summaries.append(summary)
    for family in ("single", "full"):
        for seed in config["seeds"]:
            pair = [r for r in trials if r["seed"] == seed and r["model_id"] in (family, family + "-gain80")]
            for key in ("initial_state_sha256", "minibatch_order_sha256", "probe_row_indices"):
                if pair[0][key] != pair[1][key]:
                    raise ValueError("gain pair lost common initialization or input order")
    final = {"protocol": config, "provenance": provenance, "summaries": summaries,
             "trials": trials, "test_files_opened": False,
             "environment": {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform()},
             "elapsed_trial_seconds": sum(r["elapsed_seconds"] for r in trials)}
    write_json(output / "result.json", final)
    return final
