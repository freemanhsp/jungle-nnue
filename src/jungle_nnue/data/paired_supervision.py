"""Bounded paired labels and a new holdout with historical graph anchors."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import gzip
import io
import json
from pathlib import PurePosixPath
import time
import zipfile
import numpy as np
from .development import DATASET_SCHEMA, sha256_file
from .grouping import GameGroups
from .katago_v201 import RawRow, _read_header, decode_row, SET_BITS
from .research import row_family, write_split
from .sampling import sample_archive
from .source_values import verify_identity
from .supervision_study import committed_config, provenance, write_json
from ..training import read_split

PAIR_SCHEMA = "jungle-paired-search-outcome-v1"
ARRAYS = (("binaryInputNCHWPacked", "|u1", (48, 11)),
          ("globalInputNC", "<f4", (64,)), ("globalTargetsNC", "<f4", (64,)))


def numeric_arrays(path, max_rows=100000):
    """Validate bounded headers, then fully read three numeric arrays and CRCs."""
    arrays, counts = [], []
    with zipfile.ZipFile(path) as archive:
        for name, dtype, tail in ARRAYS:
            matches = [n for n in archive.namelist() if n in (name, name + ".npy")]
            if len(matches) != 1:
                raise ValueError("ambiguous/missing numeric array")
            info = archive.getinfo(matches[0])
            with archive.open(info) as stream:
                n = _read_header(stream, dtype, tail, info.file_size)
            if not 0 < n <= max_rows:
                raise ValueError("source row bound exceeded")
            with archive.open(info) as stream:
                a = np.load(io.BytesIO(stream.read()), allow_pickle=False, max_header_size=65536)
            if a.dtype != np.dtype(dtype) or a.shape != (n, *tail) or not a.flags.c_contiguous:
                raise ValueError("numeric array layout mismatch")
            arrays.append(a)
            counts.append(n)
    if len(set(counts)) != 1:
        raise ValueError("numeric array row counts differ")
    return arrays


def coarse_indices(arrays):
    """Necessary conditions only; decode_row performs candidate semantic checks."""
    _, g, t = arrays
    mask = ((g[:, 0] == 0) & (g[:, 6] == 0) & (g[:, 7] == 0)
            & (g[:, 26] == 0) & (g[:, 27] == 0) & (g[:, 28] == 1)
            & (g[:, 29:32] == 0).all(1) & (t[:, 33] == 1)
            & (t[:, 52] == 0) & (t[:, 25] > 0))
    return np.flatnonzero(mask).tolist()


def decoded(arrays, index):
    return decode_row(RawRow(arrays[0][index].tobytes(), tuple(map(float, arrays[1][index])),
                             tuple(map(float, arrays[2][index]))))


def candidate(obs):
    if (obs.stage != 0 or (obs.scoring, obs.draw, obs.loop) != (0, "draw", "none")
            or not obs.standard_inventory or obs.target_origin != "main_game"
            or obs.hit_turn_limit or obs.row_weight <= 0):
        return False
    if obs.outcome not in ((1, 0, 0), (0, 1, 0), (0, 0, 1)) or any(obs.history):
        raise ValueError("fixed-profile candidate has soft final target/history")
    return True


def paired_metadata(arrays, index, obs):
    t = arrays[2][index]
    mode, start = float(t[55]), float(t[53])
    if (mode != int(mode) or mode < 0 or start != int(start) or start < 0
            or obs.turn_index < start):
        raise ValueError("invalid generation metadata")
    positions = [byte * 8 + bit for byte, value in enumerate(arrays[0][index, 39].tolist())
                 for bit in SET_BITS[value]]
    square = None if not positions else positions[0] // 9 * 7 + positions[0] % 9
    raw = list(obs.search_target)
    if any(v < 0 or v > 1 for v in raw) or abs(sum(raw) - 1) > 1e-5:
        raise ValueError("search probability outside exact nonnegative simplex tolerance")
    return {"paired_schema": PAIR_SCHEMA, "search_wld": [v / sum(raw) for v in raw],
            "source_search_wld": raw, "raw_nn_winloss": obs.raw_nn_winloss,
            "metadata": {"mode": int(mode), "start_turn_index": int(start),
                "turn_after_start": obs.turn_index - int(start),
                "initial_hint_row": mode == 5 and obs.turn_index == start,
                "network_changed_during_game": float(t[49]), "networks_behind_latest": float(t[50]),
                "preanalysis": list(obs.preanalysis_result), "preanalysis_square": square}}


def observation_record(obs, member, index):
    return {"schema": DATASET_SCHEMA, "board": list(obs.board),
        "common_globals": list(obs.common_globals), "history": [list(h) for h in obs.history],
        "rules": {"scoring": 0, "draw": "draw", "loop": "none"},
        "target_wld": list(obs.outcome), "weight": obs.row_weight,
        "source": {"npz": PurePosixPath(member["path"]).name, "sha256": member["sha256"],
            "row_zero_based": index, "archive_member": member["archive_member"],
            "training_step": member["training_step"], "game_hash": obs.game_hash,
            "turn_index": obs.turn_index, "visits": obs.visits, "target_origin": obs.target_origin}}


def row_id(row):
    return row["source"]["sha256"], row["source"]["row_zero_based"]


def hard_fingerprint(rows):
    """Order + visible values + hard labels + weights + groups, no new metadata."""
    h = hashlib.sha256()
    for r in rows:
        value = {k: r[k] for k in ("schema", "board", "common_globals", "history", "rules",
                                  "target_wld", "weight", "source", "group_id")}
        h.update(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()


def isolate(groups, historical_games, nontraining_games, train, dev, new):
    membership = {game: group for group, games in groups.components().items() for game in games}
    blocked = {membership[g] for g in nontraining_games}
    historical = {membership[g] for g in historical_games}
    clean_train = [dict(r, group_id=membership[r["source"]["game_hash"]]) for r in train
                   if membership[r["source"]["game_hash"]] not in blocked]
    clean_dev = [dict(r, group_id=membership[r["source"]["game_hash"]]) for r in dev]
    clean_e = [dict(r, group_id=membership[r["source"]["game_hash"]]) for r in new
               if membership[r["source"]["game_hash"]] not in historical]
    sets = [{r["group_id"] for r in rows} for rows in (clean_train, clean_dev, clean_e)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("cross-split component leakage")
    return {"train": clean_train, "dev": clean_dev, "e": clean_e}


def feasibility(splits, original, limits):
    counts = {s: {"rows": len(r), "groups": len({v["group_id"] for v in r})} for s, r in splits.items()}
    retention = {s: len(splits[s]) / len(original[s]) for s in ("train", "dev")}
    failures = [s + "_groups" for s in splits if counts[s]["groups"] < limits["min_groups"][s]]
    failures += [s + "_retention" for s in retention if retention[s] < limits["min_retention"]]
    return {"passed": not failures, "failures": failures, "counts": counts, "retention": retention}


def state_audit(rows):
    return {"rows": len(rows), "modes": dict(Counter(r["metadata"]["mode"] for r in rows)),
        "preanalysis_global_vectors": dict(Counter(json.dumps(r["metadata"]["preanalysis"]) for r in rows)),
        "preanalysis_spatial_nonempty_rows": sum(r["metadata"]["preanalysis_square"] is not None for r in rows),
        "search_sum_max_normalization": max((abs(sum(r["source_search_wld"]) - 1) for r in rows), default=0),
        "source_visits": dict(Counter(r["source"]["visits"] for r in rows)),
        "hard_outcomes": dict(Counter(r["target_wld"].index(1) for r in rows)),
        "periods": dict(Counter(r["source"]["training_step"] for r in rows))}


def checked_json(path, digest):
    if sha256_file(path) != digest:
        raise ValueError("manifest/result hash changed: " + str(path))
    return json.loads(path.read_text())


def checked_arrays(folder, member):
    relative = PurePosixPath(member["path"])
    if len(relative.parts) != 2 or relative.parts[0] != "npz" or relative.name in (".", ".."):
        raise ValueError("invalid NPZ path")
    path = folder / relative.as_posix()
    if path.stat().st_size != member["bytes"] or sha256_file(path) != member["sha256"]:
        raise ValueError("NPZ identity changed")
    return numeric_arrays(path)


def prepare(root, protocol):
    config = committed_config(root, protocol)
    if config["experiment_id"] != "paired-supervision-data-v1":
        raise ValueError("unsupported preparation protocol")
    output, source = (root / config[k] for k in ("output", "new_source"))
    if output.exists() or source.exists():
        raise ValueError("preserve existing preparation and extraction")
    tick = time.perf_counter()
    old = root / config["development_dataset"]
    old_manifest = checked_json(old / "manifest.json", config["development_manifest_sha256"])
    original = {s: read_split(old / (name + ".jsonl"), old_manifest["splits"][name])
                for s, name in (("train", "medium"), ("dev", "dev"))}
    needed = {row_id(r): r for rows in original.values() for r in rows}
    historical_games, nontraining_games, groups = set(), set(), GameGroups()
    edges = []
    def anchor(game, family):
        groups.add(game, family)
        edges.append((game, family))
    for item in config["historical_datasets"]:
        path = root / item["path"]
        manifest = checked_json(path / "manifest.json", item["sha256"])
        for split, stats in manifest["splits"].items():
            if split == "small":
                continue
            for r in read_split(path / stats["path"], stats):
                game = r["source"]["game_hash"]
                anchor(game, row_family(r))
                historical_games.add(game)
                if split in ("dev", "test"):
                    nontraining_games.add(game)
    members = {}
    for item in config["historical_sources"]:
        folder = root / item["path"]
        manifest = checked_json(folder / "manifest.json", item["sha256"])
        for member in manifest["members"]:
            name = member["archive_member"]
            if name in members and members[name][1] != member:
                raise ValueError("historical source identities disagree")
            members.setdefault(name, (folder, member))
    if sorted(members) != sorted(config["sampling"]["excluded_archive_members"]):
        raise ValueError("frozen exclusions do not cover historical source inventory")
    verified, inventory = {}, []
    for ordinal, (folder, member) in enumerate(members.values(), 1):
        a = checked_arrays(folder, member)
        ids = coarse_indices(a)
        semantic_candidates = 0
        for index in ids:
            obs = decoded(a, index)
            if not candidate(obs):
                continue
            semantic_candidates += 1
            anchor(obs.game_hash, obs.board_family())
            historical_games.add(obs.game_hash)
            identity = (member["sha256"], index)
            if identity in needed:
                r = needed[identity]
                verify_identity(r, obs)
                if any(r["source"][k] != member[k] for k in ("sha256", "archive_member", "training_step")):
                    raise ValueError("row/member provenance differs")
                verified[identity] = dict(r, **paired_metadata(a, index, obs))
        inventory.append({**member, "container_rows": len(a[0]), "coarse_rows": len(ids),
                          "candidate_rows": semantic_candidates})
        if ordinal % 20 == 0 or ordinal == len(members):
            print("historical graph/label shards", ordinal, "/", len(members), flush=True)
    if set(verified) != set(needed):
        raise ValueError("existing train/D identity missing in candidate intersection")
    retained, excluded = {}, {}
    for s, rows in original.items():
        matched = [verified[row_id(r)] for r in rows]
        retained[s] = [r for r in matched if not r["metadata"]["initial_hint_row"]]
        excluded[s] = {"initial_hint_rows": len(rows) - len(retained[s])}
    sampling = sample_archive(root / config["archive"], config["sampling"],
        json.loads((root / config["verification"]).read_text()), source)
    new, new_inventory, new_hints, total_candidates = [], [], 0, 0
    for ordinal, member in enumerate(sampling["members"], 1):
        a = checked_arrays(source, member)
        ids = coarse_indices(a)
        n = 0
        for index in ids:
            obs = decoded(a, index)
            if not candidate(obs):
                continue
            n += 1
            total_candidates += 1
            if total_candidates > config["limits"]["max_candidate_rows"]:
                raise ValueError("new candidate bound exceeded")
            anchor(obs.game_hash, obs.board_family())
            r = dict(observation_record(obs, member, index), **paired_metadata(a, index, obs))
            if r["metadata"]["initial_hint_row"]:
                new_hints += 1
            else:
                new.append(r)
        new_inventory.append({**member, "container_rows": len(a[0]), "coarse_rows": len(ids), "candidate_rows": n})
        if ordinal % 10 == 0 or ordinal == len(sampling["members"]):
            print("new structural shards", ordinal, "/", len(sampling["members"]), flush=True)
    splits = isolate(groups, historical_games, nontraining_games, retained["train"], retained["dev"], new)
    output.mkdir(parents=True, exist_ok=False)
    stats = {s: write_split(output / (s + ".jsonl"), rows) for s, rows in splits.items()}
    stats["e"].pop("targets")
    with gzip.open(output / "graph-anchors.json.gz", "wt") as stream:
        json.dump({"edges": sorted(set(edges)), "historical_games": sorted(historical_games),
                   "nontraining_games": sorted(nontraining_games)}, stream, separators=(",", ":"))
    fingerprints = {s: {"original": hard_fingerprint(original[s]), "paired": hard_fingerprint(splits[s]),
                        "exact_hard_reuse": hard_fingerprint(original[s]) == hard_fingerprint(splits[s])}
                    for s in ("train", "dev")}
    report = {"schema_version": 1, "paired_schema": PAIR_SCHEMA, "experiment_id": config["experiment_id"],
        "protocol": config, "provenance": provenance(root, protocol), "splits": stats,
        "historical_inventory": inventory, "new_inventory": new_inventory,
        "historical_container_rows": sum(m["container_rows"] for m in inventory),
        "historical_semantic_candidate_rows": sum(m["candidate_rows"] for m in inventory),
        "new_container_rows": sum(m["container_rows"] for m in new_inventory),
        "new_candidate_rows": total_candidates, "new_hint_rows": new_hints,
        "new_historically_linked_rows": len(new) - len(splits["e"]),
        "exclusions": excluded, "train_bridge_excluded_rows": len(retained["train"]) - len(splits["train"]),
        "graph": groups.report(), "fingerprints": fingerprints,
        "graph_anchors": {"path": "graph-anchors.json.gz",
                          "sha256": sha256_file(output / "graph-anchors.json.gz")},
        "state_audit": {s: state_audit(splits[s]) for s in ("train", "dev")},
        "feasibility": feasibility(splits, original, config["limits"]),
        "new_sample_bytes": sampling["sample_bytes"], "elapsed_seconds": time.perf_counter() - tick,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "audit_scope": "all numeric container headers/CRCs/hashes; semantic decoding of necessary-condition candidates only",
        "e_model_predictions": False, "old_test_model_predictions": False}
    write_json(output / "manifest.json", report)
    print("preparation gate", report["feasibility"], flush=True)
    return report
