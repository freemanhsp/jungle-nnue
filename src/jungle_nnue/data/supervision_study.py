"""Bounded hard-label expansion, historical isolation, and signal summaries."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import time

from .development import collect_candidates, sha256_file
from .grouping import GameGroups
from .pikafish_reserve import read_split
from .research import row_family, write_split
from ..features import COMMON_GLOBALS, SHARED_FEATURE_SCHEMA, extract_features


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def committed_config(root, path):
    relative = path.resolve().relative_to(root.resolve()).as_posix()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=root):
        raise ValueError("commit code/protocol before a real run")
    payload = subprocess.check_output(["git", "show", "HEAD:" + relative], cwd=root)
    if payload != path.read_bytes():
        raise ValueError("protocol differs from committed bytes")
    return json.loads(payload)


def provenance(root, protocol):
    files = [*sorted((root / "src/jungle_nnue").glob("*.py")),
             *sorted((root / "src/jungle_nnue/data").glob("*.py"))]
    return {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root)),
            "protocol_sha256": sha256_file(protocol),
            "code_sha256": {p.relative_to(root).as_posix(): sha256_file(p) for p in files}}


def group_mass(rows):
    totals = defaultdict(float)
    for row in rows:
        totals[row["group_id"]] += row["weight"]
    return [r["weight"] / totals[r["group_id"]] / len(totals) for r in rows]


def slice_name(row, axis):
    if axis == "period":
        return str(row["source"]["training_step"])
    if axis == "pieces":
        count = sum(p != 0 for p in row["board"])
        return "01-08" if count <= 8 else "09-12" if count <= 12 else "13-16"
    if axis == "turn_index":
        turn = row["source"]["turn_index"]
        return "000-063" if turn < 64 else "064-127" if turn < 128 else "128+"
    utility = row["common_globals"][-1]
    return "negative" if utility < -0.05 else "positive" if utility > 0.05 else "near_zero"


def summarize(rows):
    mass = group_mass(rows)
    sizes = Counter(r["group_id"] for r in rows)
    contexts = []
    for j in range(COMMON_GLOBALS):
        values = [r["common_globals"][j] for r in rows]
        mean = sum(w * v for w, v in zip(mass, values))
        contexts.append({"index": j, "min": min(values), "max": max(values),
                         "group_weighted_mean": mean,
                         "group_weighted_sd": math.sqrt(sum(w * (v - mean)**2 for w, v in zip(mass, values)))})
    slices = {}
    for axis in ("period", "pieces", "turn_index", "utility"):
        cells = defaultdict(list)
        for i, row in enumerate(rows):
            cells[slice_name(row, axis)].append(i)
        slices[axis] = {}
        for key, indices in sorted(cells.items()):
            weight = sum(mass[i] for i in indices)
            slices[axis][key] = {"rows": len(indices), "groups": len({rows[i]["group_id"] for i in indices}),
                "group_mass": weight,
                "wld": [sum(mass[i] * rows[i]["target_wld"][c] for i in indices) / weight for c in range(3)]}
    return {"rows": len(rows), "games": len({r["source"]["game_hash"] for r in rows}),
            "groups": len(sizes), "group_rows_median": statistics.median(sizes.values()),
            "group_rows_max": max(sizes.values()), "board_families": len({row_family(r) for r in rows}),
            "group_wld": [sum(w * r["target_wld"][c] for w, r in zip(mass, rows)) for c in range(3)],
            "row_wld": [sum(r["weight"] * r["target_wld"][c] for r in rows) / sum(r["weight"] for r in rows) for c in range(3)],
            "contexts": contexts, "slices": slices}


def feature_support(train, dev):
    support = [set() for _ in range(1136)]
    dev_features = [extract_features(r, SHARED_FEATURE_SCHEMA).active_ids for r in dev]
    for row in train:
        for index in extract_features(row, SHARED_FEATURE_SCHEMA).active_ids:
            support[index].add(row["group_id"])
    result = {}
    mass = group_mass(dev)
    for name, low, high in (("position", 0, 1008), ("shared_relation", 1008, 1136)):
        counts = [len(g) for g in support[low:high]]
        active = [{i for i in ids if low <= i < high} for ids in dev_features]
        dev_ids = set().union(*active)
        result[name] = {"vocabulary": high-low, "train_active": sum(c > 0 for c in counts),
            "train_support_le10": sum(0 < c <= 10 for c in counts), "dev_active": len(dev_ids),
            "dev_unseen_ids": sorted(i for i in dev_ids if not support[i]),
            "dev_group_mass_any_unseen": sum(w for w, ids in zip(mass, active) if any(not support[i] for i in ids)),
            "dev_group_mass_any_support_le10": sum(w for w, ids in zip(mass, active) if any(len(support[i]) <= 10 for i in ids)),
            "independent_group_support": counts}
    return result


def historical_audit(root, config):
    dataset = root / config["historical_dataset"]
    if sha256_file(dataset / "manifest.json") != config["historical_manifest_sha256"]:
        raise ValueError("historical manifest changed")
    manifest = json.loads((dataset / "manifest.json").read_text())
    rows = {s: read_split(dataset / (s + ".jsonl"), manifest["splits"][s]) for s in ("train", "dev")}
    scores = {}
    mass = group_mass(rows["dev"])
    for item in config["historical_predictions"]:
        folder = root / item["directory"]
        if sha256_file(folder / "result.json") != item["result_sha256"]:
            raise ValueError("historical prediction manifest changed")
        info = json.loads((folder / "result.json").read_text())
        path = folder / "dev-predictions.jsonl"
        if sha256_file(path) != info["artifacts"][path.name]["sha256"]:
            raise ValueError("historical predictions changed")
        predictions = [json.loads(line) for line in path.read_text().splitlines()]
        if len(predictions) != len(rows["dev"]):
            raise ValueError("prediction row mismatch")
        losses = []
        for row, prediction in zip(rows["dev"], predictions):
            if any(row[k] != prediction[k] for k in ("source", "group_id", "target_wld", "weight")):
                raise ValueError("historical prediction identity mismatch")
            losses.append(-sum(q * math.log(max(p, 1e-12)) for p, q in zip(prediction["torch_wld"], row["target_wld"])))
        detail = {"group_ce": sum(w*v for w,v in zip(mass,losses)), "slices": {}}
        for axis in ("period", "pieces", "turn_index", "utility"):
            cells = defaultdict(list)
            for i, row in enumerate(rows["dev"]):
                cells[slice_name(row, axis)].append(i)
            detail["slices"][axis] = {k: sum(mass[i]*losses[i] for i in ids)/sum(mass[i] for i in ids) for k,ids in cells.items()}
        scores[item["id"]] = detail
    return {"splits": {s: summarize(r) for s,r in rows.items()},
            "coverage": feature_support(rows["train"], rows["dev"]),
            "historical_selected_predictions": scores, "test_files_opened": False,
            "slice_weighting": "global group mass restricted to each slice; contributions add, slices not independent"}


def partition_expansion(old_train, anchors, new_candidates, seed, period_bounds):
    """Joint graph; any non-training history quarantines the entire component."""
    graph = GameGroups()
    old_games = {r["source"]["game_hash"] for r in old_train}
    all_old = {game for game, _ in anchors}
    if not old_games <= all_old:
        raise ValueError("historical anchors omit training games")
    for game, family in anchors:
        graph.add(game, family)
    for row, family in new_candidates:
        graph.add(row["source"]["game_hash"], family)
    components = graph.components()
    membership = {g: component for component,games in components.items() for g in games}
    blocked = {c for c,games in components.items() if set(games) & (all_old-old_games)}
    historical = {membership[g] for g in all_old}
    small = [{**r, "group_id": membership[r["source"]["game_hash"]]} for r in old_train
             if membership[r["source"]["game_hash"]] not in blocked]
    new_groups = defaultdict(list)
    for row, _ in new_candidates:
        group = membership[row["source"]["game_hash"]]
        if group not in historical:
            new_groups[group].append({**row, "group_id": group})
    strata = defaultdict(list)
    for group, records in new_groups.items():
        period = min(r["source"]["training_step"] for r in records)
        strata[sum(period >= bound for bound in period_bounds)].append(group)
    assignments = {}
    for groups in strata.values():
        order = sorted(groups, key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).digest())
        ntrain, ndev = int(len(order)*0.7), int(len(order)*0.15)
        for i,g in enumerate(order):
            assignments[g] = "medium" if i<ntrain else "dev" if i<ntrain+ndev else "test"
    records = {"small": small, "medium": list(small), "dev": [], "test": []}
    for group, values in new_groups.items():
        records[assignments[group]].extend(values)
    overlap = {}
    for a,b in (("medium","dev"),("medium","test"),("dev","test")):
        for name,key in (("game",lambda r:r["source"]["game_hash"]),("board",row_family),("group",lambda r:r["group_id"])):
            overlap[f"{a}_{b}_{name}"] = len({key(r) for r in records[a]} & {key(r) for r in records[b]})
    if any(overlap.values()):
        raise ValueError("split overlap after joint grouping")
    return records, {"overlap": overlap, "historical_anchor_games": len(all_old),
        "quarantined_old_train_rows": len(old_train)-len(small),
        "excluded_new_rows_linked_to_any_history": len(new_candidates)-sum(map(len,new_groups.values())),
        "new_unseen_groups": len(new_groups), "largest_new_group_games": max((len(components[g]) for g in new_groups),default=0),
        "old_train_rows_identical": len(small)==len(old_train),
        "group_ids_may_change": True,
        "scope": "joint sampled candidates only; unseen archive connections remain unknown"}


def prepare(root, protocol, source, output):
    config = committed_config(root, protocol)
    if output.exists():
        raise ValueError("preserve existing study output")
    output.mkdir(parents=True)
    tick = time.perf_counter()
    audit = historical_audit(root, config)
    write_json(output / "historical-audit.json", audit)
    print("historical signal audit saved", flush=True)
    anchors = []
    checked = 0
    for item in config["anchor_sources"]:
        folder = root / item["path"]
        if sha256_file(folder / "manifest.json") != item["sha256"]:
            raise ValueError("historical source manifest changed")
        settings = json.loads((folder / "manifest.json").read_text())["config"]
        candidates,n,_,_ = collect_candidates(folder,settings)
        anchors.extend((r["source"]["game_hash"],family) for r,family in candidates)
        checked += n
        print("historical anchors decoded", folder.name, n, flush=True)
    legacy = root / config["legacy_dataset"]
    if sha256_file(legacy / "manifest.json") != config["legacy_manifest_sha256"]:
        raise ValueError("legacy manifest changed")
    legacy_manifest = json.loads((legacy / "manifest.json").read_text())
    for split in ("train","dev"):
        anchors.extend((r["source"]["game_hash"],row_family(r)) for r in read_split(legacy/(split+".jsonl"),legacy_manifest["splits"][split]))
    sampling = json.loads((source / "manifest.json").read_text())
    if sampling["config"] != config["sampling"]:
        raise ValueError("new sample does not match frozen protocol")
    old_members = set()
    for item in config["anchor_sources"]:
        old_members.update(m["archive_member"] for m in json.loads((root/item["path"]/"manifest.json").read_text())["members"])
    if old_members & {m["archive_member"] for m in sampling["members"]}:
        raise ValueError("new source overlaps historical source")
    candidates,n,filtered,_ = collect_candidates(source,config["sampling"])
    print("new candidates decoded", n, len(candidates), flush=True)
    if len(candidates)>config["limits"]["max_candidate_rows"]:
        raise ValueError("candidate row budget exceeded")
    previous = root / config["historical_dataset"]
    pm = json.loads((previous / "manifest.json").read_text())
    train = read_split(previous / "train.jsonl",pm["splits"]["train"])
    records,isolation = partition_expansion(train,anchors,candidates,config["split_seed"],config["period_bounds"])
    sizes = {s:len({r["group_id"] for r in rows}) for s,rows in records.items()}
    write_json(output / "feasibility.json", {"groups":sizes,"isolation":isolation,"new_rows_checked":n,"candidate_rows":len(candidates),"filtered_nonexclusive":dict(filtered)})
    if any(sizes[s]<config["limits"]["min_groups"][s] for s in sizes):
        raise ValueError("insufficient clean components; feasibility report retained")
    if isolation["largest_new_group_games"]>config["limits"]["max_component_games"]:
        raise ValueError("large connected component; stop and inspect")
    stats = {s:write_split(output/(s+".jsonl"),r) for s,r in records.items()}
    manifest = {"schema_version":1,"dataset_id":"data-supervision-v1","splits":stats,
        "protocol":config,"provenance":provenance(root,protocol),"isolation":isolation,
        "historical_anchor_rows_decoded":checked,"new_rows_checked":n,
        "new_candidate_rows":len(candidates),"filtered_nonexclusive":dict(filtered),
        "source_manifest_sha256":sha256_file(source/"manifest.json"),
        "elapsed_seconds":time.perf_counter()-tick,"test_model_evaluated":False}
    write_json(output/"manifest.json",manifest)
    description = {s:summarize(records[s]) for s in ("small","medium","dev")}
    description["coverage"] = {s:feature_support(records[s],records["dev"]) for s in ("small","medium")}
    write_json(output/"development-audit.json",description)
    return manifest
