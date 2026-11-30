"""Match frozen development predictions to source values, without training."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import io
import json
import math
from pathlib import Path, PurePosixPath
import platform
import random
import statistics
import time
import zipfile

from .development import sha256_file
from .katago_v201 import RawRow, _read_header, decode_row
from .pikafish_reserve import read_split
from .supervision_study import committed_config, provenance, write_json
from ..holdout import assess


def selected_observations(path, indices, max_rows=100000):
    """Read only existing numeric arrays; decode requested rows, no pickle."""
    import numpy as np

    if not indices or any(type(i) is not int or i < 0 for i in indices) or len(set(indices)) != len(indices):
        raise ValueError("source indices must be distinct nonnegative integers")
    specs = (("binaryInputNCHWPacked", "|u1", (48, 11)),
             ("globalInputNC", "<f4", (64,)), ("globalTargetsNC", "<f4", (64,)))
    counts = []
    with zipfile.ZipFile(path) as archive:
        for name, dtype, tail in specs:
            matches = [n for n in archive.namelist() if n in (name, name + ".npy")]
            if len(matches) != 1:
                raise ValueError("ambiguous or missing numeric source array")
            info = archive.getinfo(matches[0])
            with archive.open(info) as stream:
                counts.append(_read_header(stream, dtype, tail, info.file_size))
    if len(set(counts)) != 1 or not 0 < counts[0] <= max_rows or max(indices) >= counts[0]:
        raise ValueError("source row count or requested index outside bounds")
    with np.load(path, allow_pickle=False, max_header_size=65536) as source:
        arrays = [source[name] for name, _, _ in specs]
        for array, (_, dtype, tail) in zip(arrays, specs):
            if array.dtype != np.dtype(dtype) or array.shape != (counts[0], *tail) or not array.flags.c_contiguous:
                raise ValueError("source array dtype, shape, or order changed")
        result = {}
        for index in indices:
            raw = RawRow(arrays[0][index].tobytes(), tuple(map(float, arrays[1][index])),
                         tuple(map(float, arrays[2][index])))
            obs = decode_row(raw)
            mode, start = raw.targets[55], raw.targets[53]
            if mode != int(mode) or mode < 0 or start != int(start) or start < 0 or obs.turn_index < start:
                raise ValueError("invalid source generation metadata")
            result[index] = (obs, {"mode": int(mode), "start_turn_index": int(start),
                "turn_after_start": obs.turn_index - int(start),
                "initial_hint_row": mode == 5 and obs.turn_index == start,
                "network_changed_during_game": raw.targets[49],
                "networks_behind_latest": raw.targets[50],
                "preanalysis": list(obs.preanalysis_result)})
    return result, counts[0]


def verify_identity(row, obs):
    source = row["source"]
    checks = ((row["board"], list(obs.board)), (row["common_globals"], list(obs.common_globals)),
        (row["history"], [list(h) for h in obs.history]), (row["target_wld"], list(obs.outcome)),
        (row["weight"], obs.row_weight), (source["game_hash"], obs.game_hash),
        (source["turn_index"], obs.turn_index), (source["visits"], obs.visits),
        (source["target_origin"], obs.target_origin))
    if any(a != b for a, b in checks) or row["rules"] != {"scoring": obs.scoring, "draw": obs.draw, "loop": obs.loop}:
        raise ValueError("source observation identity differs from prepared row")
    if obs.stage != 0 or not obs.standard_inventory or obs.hit_turn_limit or any(obs.history):
        raise ValueError("source row no longer matches the fixed development profile")


def row_errors(row, priors):
    y = row["target_wld"][0] - row["target_wld"][1]
    values = {"raw_nn": row["raw_nn_winloss"], "search": row["search_wld"][0] - row["search_wld"][1],
              **{"f1_seed" + seed: p[0] - p[1] for seed, p in row["f1_wld"].items()}, **priors}
    if any(not math.isfinite(v) or abs(v) > 1.000001 for v in values.values()):
        raise ValueError("invalid W-L value")
    errors = {k: {"mse": (v-y)**2, "mae": abs(v-y), "bias": v-y} for k, v in values.items()}
    seeds = [v for k, v in errors.items() if k.startswith("f1_seed")]
    if not seeds:
        raise ValueError("missing frozen F1 predictions")
    errors["f1_seed_mean"] = {k: statistics.mean(s[k] for s in seeds) for k in ("mse", "mae", "bias")}
    return errors


def value_metrics(rows, priors):
    if not rows:
        raise ValueError("no matched rows")
    totals = defaultdict(float)
    errors = [row_errors(r, priors) for r in rows]
    for r in rows:
        if not math.isfinite(r["weight"]) or r["weight"] <= 0:
            raise ValueError("invalid row weight")
        totals[r["group_id"]] += r["weight"]
    mass = [r["weight"] / totals[r["group_id"]] / len(totals) for r in rows]
    weight = sum(r["weight"] for r in rows)
    metrics, groups = {}, {}
    for name in errors[0]:
        if any(set(e) != set(errors[0]) for e in errors):
            raise ValueError("inconsistent prediction series")
        metrics[name] = {"group_" + k: sum(m * e[name][k] for m, e in zip(mass, errors))
                         for k in ("mse", "mae", "bias")}
        metrics[name].update({"row_" + k: sum(r["weight"] * e[name][k] for r, e in zip(rows, errors)) / weight
                              for k in ("mse", "mae", "bias")})
        grouped = defaultdict(float)
        for r, e in zip(rows, errors):
            grouped[r["group_id"]] += r["weight"] * e[name]["mse"] / totals[r["group_id"]]
        groups[name] = dict(grouped)
    return metrics, groups, mass


def paired_intervals(group_mse, config):
    groups = sorted(group_mse["raw_nn"])
    rng = random.Random(config["seed"])
    pairs = (("search", "raw_nn"), ("f1_seed_mean", "raw_nn"), ("f1_seed_mean", "search"))
    differences = {a + "_minus_" + b: [group_mse[a][g] - group_mse[b][g] for g in groups] for a, b in pairs}
    samples = {k: [] for k in differences}
    for _ in range(config["resamples"]):
        indices = rng.choices(range(len(groups)), k=len(groups))
        for name, values in differences.items():
            samples[name].append(sum(values[i] for i in indices) / len(groups))
    lo, hi = config["indices"]
    return {k: {"mean_group_mse_difference": statistics.mean(values),
                "descriptive_95_interval": [sorted(samples[k])[lo], sorted(samples[k])[hi]]}
            for k, values in differences.items()}


def slice_key(row, axis):
    if axis == "outcome":
        return ("win", "loss", "draw")[row["target_wld"].index(1)]
    if axis == "pieces":
        n = sum(p != 0 for p in row["board"])
        return "01-08" if n <= 8 else "09-12" if n <= 12 else "13-16"
    if axis == "turn_after_start":
        t = row["metadata"]["turn_after_start"]
        return "000-063" if t < 64 else "064-127" if t < 128 else "128+"
    if axis == "utility":
        u = row["common_globals"][-1]
        return "negative" if u < -.05 else "positive" if u > .05 else "near_zero"
    if axis == "visits":
        v = row["source"]["visits"]
        return "000-128" if v <= 128 else "129-512" if v <= 512 else "513+"
    return str(row["source"]["training_step"])


def summarize(rows, config, prior_wld):
    priors = {"zero": 0., **{kind + "_prior": p[0] - p[1] for kind, p in prior_wld.items()}}
    metrics, groups, mass = value_metrics(rows, priors)
    errors = [row_errors(r, priors) for r in rows]
    slices = {}
    for axis in config["slices"]:
        cells = defaultdict(list)
        for i, row in enumerate(rows):
            cells[slice_key(row, axis)].append(i)
        slices[axis] = {}
        for key, indices in sorted(cells.items()):
            amount = sum(mass[i] for i in indices)
            slices[axis][key] = {"rows": len(indices), "groups": len({rows[i]["group_id"] for i in indices}),
                "group_mass": amount, "group_mse": {name: sum(mass[i]*errors[i][name]["mse"] for i in indices)/amount
                                                     for name in metrics}}
    wld = {"search": assess(rows, [r["search_wld"] for r in rows])[0]}
    for seed in config["seeds"]:
        wld["f1_seed" + str(seed)] = assess(rows, [r["f1_wld"][str(seed)] for r in rows])[0]
    wld["f1_seed_mean"] = {k: statistics.mean(wld["f1_seed"+str(s)][k] for s in config["seeds"])
                           for k in ("equal_group_cross_entropy", "cross_entropy", "accuracy", "brier_sum_3_classes")}
    for kind, p in prior_wld.items():
        wld[kind + "_prior"] = assess(rows, [p]*len(rows))[0]
    hint = [r for r in rows if r["metadata"]["initial_hint_row"]]
    clean = [r for r in rows if not r["metadata"]["initial_hint_row"]]
    return {"rows": len(rows), "groups": len(groups["raw_nn"]), "metrics": metrics,
        "comparisons": paired_intervals(groups, config["bootstrap"]), "group_mse": groups,
        "wld_metrics": wld, "slices": slices,
        "group_wld": [sum(m*r["target_wld"][c] for m, r in zip(mass, rows)) for c in range(3)],
        "row_wld": [sum(r["weight"]*r["target_wld"][c] for r in rows)/sum(r["weight"] for r in rows) for c in range(3)],
        "source_modes": dict(Counter(str(r["metadata"]["mode"]) for r in rows)),
        "initial_hint_rows": len(hint),
        "without_initial_hint_metrics": value_metrics(clean, priors)[0] if hint and clean else None,
        "raw_search_mse": sum(m*(r["raw_nn_winloss"]-(r["search_wld"][0]-r["search_wld"][1]))**2 for m,r in zip(mass,rows)),
        "f1_aggregation": "mean per-seed errors, not probability ensemble"}


def checked_json(path, expected):
    if sha256_file(path) != expected:
        raise ValueError("frozen input hash changed: " + str(path))
    return json.loads(path.read_text())


def run(root, protocol, output):
    config = committed_config(root, protocol)
    if config["schema_version"] != 1 or config["split"] != "dev" or config["seeds"] != [1729,1730,1731]:
        raise ValueError("unsupported diagnostic protocol")
    if output.exists():
        raise ValueError("preserve existing diagnostic output")
    tick = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dataset, source, training = (root/config[k] for k in ("dataset", "source", "training"))
    manifest = checked_json(dataset/"manifest.json", config["dataset_manifest_sha256"])
    source_manifest = checked_json(source/"manifest.json", config["source_manifest_sha256"])
    budget = checked_json(training/"result.json", config["training_result_sha256"])
    if budget["protocol"]["dataset_manifest_sha256"] != config["dataset_manifest_sha256"]:
        raise ValueError("F1 predictions have another dataset order")
    rows = read_split(dataset/"dev.jsonl", manifest["splits"]["dev"])
    if len(rows) != config["rows"] or len({r["group_id"] for r in rows}) != config["groups"]:
        raise ValueError("development population changed")
    selected = [t for t in budget["trials"] if t["model_id"] == "f1-h64"]
    if sorted(t["seed"] for t in selected) != config["seeds"]:
        raise ValueError("missing or duplicate frozen F1 seed")
    predictions, prediction_files = {}, {}
    for trial in selected:
        relative = PurePosixPath(trial["directory"])
        if len(relative.parts) != 1 or relative.name in (".", ".."):
            raise ValueError("invalid prediction directory")
        file = training/relative.name/"dev-selected.jsonl.gz"
        if sha256_file(file) != trial["artifacts"][file.name]["sha256"]:
            raise ValueError("frozen F1 predictions changed")
        with gzip.open(file, "rt") as stream:
            p = json.load(stream)["probabilities"]
        if len(p) != len(rows):
            raise ValueError("frozen F1 prediction length changed")
        assess(rows, p)
        predictions[str(trial["seed"])] = p
        prediction_files[str(trial["seed"])] = {"path": file.relative_to(root).as_posix(),
            "sha256": sha256_file(file), "selected_step": trial["selected_step"]}
    members = {PurePosixPath(m["path"]).name: m for m in source_manifest["members"]}
    if len(members) != len(source_manifest["members"]):
        raise ValueError("duplicate source shard identity")
    needed = defaultdict(list)
    for i, row in enumerate(rows):
        needed[row["source"]["npz"]].append(i)
    if len(needed) > config["limits"]["max_shards"] or not set(needed) <= set(members):
        raise ValueError("missing source shard or shard budget exceeded")
    compressed_bytes = sum(members[n]["bytes"] for n in needed)
    if compressed_bytes > config["limits"]["max_compressed_bytes"]:
        raise ValueError("source byte budget exceeded")
    output.mkdir(parents=True, exist_ok=False)
    run_provenance = provenance(root, protocol)
    for name in ("scripts/audit_source_values.py", "scripts/verify_source_values.py"):
        if (root/name).exists():
            run_provenance["code_sha256"][name] = sha256_file(root/name)
    write_json(output/"provenance.json", run_provenance)
    matched, inventory = [None]*len(rows), []
    for ordinal, name in enumerate(sorted(needed), 1):
        member = members[name]
        relative = PurePosixPath(member["path"])
        if relative.parts != ("npz", name):
            raise ValueError("invalid source member path")
        path = source/relative.as_posix()
        if path.stat().st_size != member["bytes"] or sha256_file(path) != member["sha256"]:
            raise ValueError("source shard changed")
        ids = needed[name]
        for i in ids:
            original = rows[i]["source"]
            if any(original[k] != member[k] for k in ("sha256", "archive_member", "training_step")):
                raise ValueError("source provenance mismatch")
        observations, n = selected_observations(path, [rows[i]["source"]["row_zero_based"] for i in ids],
                                               config["limits"]["max_rows_per_shard"])
        for i in ids:
            obs, metadata = observations[rows[i]["source"]["row_zero_based"]]
            verify_identity(rows[i], obs)
            matched[i] = {**rows[i], "raw_nn_winloss": obs.raw_nn_winloss,
                "search_wld": list(obs.search_target), "metadata": metadata,
                "f1_wld": {seed: p[i] for seed,p in predictions.items()}}
        inventory.append({**member, "container_rows": n, "matched_rows": len(ids)})
        if ordinal % 10 == 0 or ordinal == len(needed):
            print("matched source shards", ordinal, "/", len(needed), flush=True)
    prior_wld = {kind: budget["baselines"]["medium"][kind]["wld"] for kind in ("row", "group")}
    result = summarize(matched, config, prior_wld)
    file = output/"matched.jsonl.gz"
    with file.open("wb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as zipped:
        with io.TextIOWrapper(zipped, encoding="utf-8") as text:
            for row in matched:
                text.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+chr(10))
    result.update({"experiment_id": config["experiment_id"], "protocol": config,
        "provenance": run_provenance, "prediction_files": prediction_files, "prior_wld": prior_wld,
        "source_inventory": inventory, "source_compressed_bytes": compressed_bytes,
        "matched_file": {"path": file.name, "sha256": sha256_file(file), "bytes": file.stat().st_size},
        "test_files_opened": False, "new_training": False, "external_model_inference": False,
        "elapsed_seconds": time.perf_counter()-tick,
        "started_utc": started, "completed_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "scope": "reused D and generation-time values; not a fair unseen-network benchmark, theoretical limit, or playing-strength test"})
    write_json(output/"result.json", result)
    return result
