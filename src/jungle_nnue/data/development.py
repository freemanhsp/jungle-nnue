"""Prepare a small, traceable observation dataset with isolated game groups."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile

from .grouping import GameGroups
from .katago_v201 import ADAPTER_VERSION, COMMON_GLOBAL_COLUMNS, decode_row, iter_npz_rows

DATASET_SCHEMA = "jungle-observation-wld-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_candidates(source: Path, config: dict) -> tuple:
    """Read all selected rows with the unchanged v1 semantic filter."""
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("config") != config or manifest.get("dataset_id") != config["dataset_id"]:
        raise ValueError("source manifest and development configuration differ")
    if config["profile"] != {"scoring": 0, "draw": "draw", "loop": "none"}:
        raise ValueError("v1 development task requires scoring0/DRAW/NONE")
    candidates = []
    filtered: Counter = Counter()
    checked = 0
    source_ids = set()
    for member in manifest["members"]:
        relative = PurePosixPath(member["path"])
        if len(relative.parts) != 2 or relative.parts[0] != "npz" or relative.name in source_ids:
            raise ValueError("invalid or duplicate source member path")
        source_ids.add(relative.name)
        path = source / relative.as_posix()
        if path.stat().st_size != member["bytes"] or sha256_file(path) != member["sha256"]:
            raise ValueError("source member differs from recorded sample")
        for index, raw in iter_npz_rows(path):
            checked += 1
            obs = decode_row(raw)
            reasons = []
            if obs.stage != 0:
                reasons.append("stage1")
            if (obs.scoring, obs.draw, obs.loop) != (0, "draw", "none"):
                reasons.append("other_rules")
            if not obs.standard_inventory:
                reasons.append("nonstandard_inventory")
            if obs.target_origin != "main_game":
                reasons.append("side_search")
            if obs.hit_turn_limit or obs.row_weight <= 0:
                reasons.append("unfinished_or_nonpositive_weight")
            filtered.update(reasons)
            if reasons:
                continue
            if tuple(obs.outcome) not in ((1, 0, 0), (0, 1, 0), (0, 0, 1)) or any(obs.history):
                raise ValueError("NONE/DRAW main-game row unexpectedly has soft target or loop history")
            record = {"schema": DATASET_SCHEMA, "board": obs.board,
                      "common_globals": obs.common_globals, "history": obs.history,
                      "rules": config["profile"], "target_wld": obs.outcome, "weight": obs.row_weight,
                      "source": {"npz": relative.name, "sha256": member["sha256"],
                                 "row_zero_based": index, "archive_member": member["archive_member"],
                                 "training_step": member["training_step"], "game_hash": obs.game_hash,
                                 "turn_index": obs.turn_index, "visits": obs.visits,
                                 "target_origin": obs.target_origin}}
            family = obs.board_family()
            candidates.append((record, family))
    return candidates, checked, filtered, manifest_path


def prepare_development(source: Path, config: dict, output: Path) -> dict:
    if output.exists():
        raise ValueError("output already exists")
    candidates, checked, filtered, manifest_path = collect_candidates(source, config)
    groups = GameGroups()
    for record, family in candidates:
        groups.add(record["source"]["game_hash"], family)
    assignments = groups.split_assignments(config["split_seed"], config["train_fraction"])
    splits: dict[str, list[tuple[dict, str]]] = {"train": [], "dev": []}
    for record, family in candidates:
        group, split = assignments[record["source"]["game_hash"]]
        record["group_id"] = group
        splits[split].append((record, family))
    for name in splits:
        splits[name].sort(key=lambda pair: (pair[0]["source"]["sha256"], pair[0]["source"]["row_zero_based"]))
    game_sets = {name: {r["source"]["game_hash"] for r, _ in rows} for name, rows in splits.items()}
    board_sets = {name: {family for _, family in rows} for name, rows in splits.items()}
    overlap = {"shared_games": len(game_sets["train"] & game_sets["dev"]),
               "shared_board_reflection_families": len(board_sets["train"] & board_sets["dev"])}
    if any(overlap.values()):
        raise ValueError("split leakage detected")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".jungle-development-", dir=output.parent) as temporary:
        staging = Path(temporary)
        statistics = {}
        for name, rows in splits.items():
            path = staging / (name + ".jsonl")
            with path.open("w", encoding="utf-8") as stream:
                for record, _ in rows:
                    stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
            labels = Counter(("win", "loss", "draw")[r["target_wld"].index(1)] for r, _ in rows)
            periods = Counter(r["source"]["training_step"] for r, _ in rows)
            statistics[name] = {"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size,
                                "rows": len(rows), "games": len(game_sets[name]),
                                "groups": len({r["group_id"] for r, _ in rows}),
                                "targets": dict(labels), "period_rows": dict(sorted(periods.items()))}
        report = {"schema_version": 1, "dataset_schema": DATASET_SCHEMA, "adapter_version": ADAPTER_VERSION,
                  "dataset_id": config["dataset_id"], "config": config,
                  "source_manifest_sha256": sha256_file(manifest_path),
                  "checked_rows": checked, "candidate_rows": len(candidates),
                  "exclusion_counts_nonexclusive": dict(filtered),
                  "common_global_columns": COMMON_GLOBAL_COLUMNS, "grouping": groups.report(),
                  "split_method": "seeded component order; 80% of components, not individual rows",
                  "split_overlap": overlap, "splits": statistics,
                  "scope": "train/dev for development only; no formal test set or full-history certification"}
        (staging / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise ValueError("output appeared during preparation")
        staging.rename(output)
    return report
