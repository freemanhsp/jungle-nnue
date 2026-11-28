"""Three-way observation partition with legacy exclusion and nested training."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tempfile

from .development import DATASET_SCHEMA, collect_candidates, sha256_file
from .grouping import GameGroups
from .katago_v201 import ADAPTER_VERSION, COMMON_GLOBAL_COLUMNS, board_family
from ..features import RULES, extract_features


def partition_groups(groups: GameGroups, protected: set[str], seed: int, fractions: dict) -> dict:
    if (type(seed) is not int or set(fractions) != {"train", "dev", "test"}
            or any(not math.isfinite(f) or f <= 0 for f in fractions.values())
            or abs(sum(fractions.values()) - 1) > 1e-12):
        raise ValueError("invalid research split seed/fractions")
    components = groups.components()
    forced = {group for group, games in components.items() if protected.intersection(games)}
    unseen = sorted(set(components) - forced,
                    key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).digest())
    if len(unseen) < 3:
        raise ValueError("three unseen independent components are required")
    train_count = max(1, min(len(unseen) - 2, int(len(unseen) * fractions["train"])))
    dev_count = max(1, min(len(unseen) - train_count - 1, int(len(unseen) * fractions["dev"])))
    names = {g: "train" for g in forced | set(unseen[:train_count])}
    names.update({g: "dev" for g in unseen[train_count:train_count + dev_count]})
    names.update({g: "test" for g in unseen[train_count + dev_count:]})
    return {game: (group, names[group]) for group, games in components.items() for game in games}


def nested_groups(training: set[str], seed: int, fraction: float) -> set[str]:
    if not training or not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("invalid nested training fraction")
    ordered = sorted(training, key=lambda g: hashlib.sha256(f"{seed}:small:{g}".encode()).digest())
    return set(ordered[:max(1, int(len(ordered) * fraction))])


def row_family(record: dict) -> str:
    return board_family(record["board"], **record["rules"])


def write_split(path: Path, records: list[dict]) -> dict:
    records = sorted(records, key=lambda r: (r["source"]["sha256"], r["source"]["row_zero_based"]))
    with path.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    return {"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size,
            "rows": len(records), "games": len({r["source"]["game_hash"] for r in records}),
            "groups": len({r["group_id"] for r in records}),
            "targets": dict(Counter(("win", "loss", "draw")[r["target_wld"].index(1)] for r in records)),
            "period_rows": dict(sorted(Counter(r["source"]["training_step"] for r in records).items())),
            "piece_count_rows": dict(sorted(Counter(sum(p != 0 for p in r["board"]) for r in records).items()))}


def prepare_research(source: Path, config: dict, legacy: Path, output: Path) -> dict:
    if output.exists():
        raise ValueError("output already exists")
    legacy_manifest_path = legacy / "manifest.json"
    previous = json.loads(legacy_manifest_path.read_text())
    if previous["dataset_id"] != config["legacy_dataset_id"] or previous["dataset_schema"] != DATASET_SCHEMA:
        raise ValueError("legacy dataset identity differs")
    groups, protected, old_boards = GameGroups(), set(), set()
    for name in ("train", "dev"):
        stats = previous["splits"][name]
        path = legacy / (name + ".jsonl")
        if stats["path"] != path.name or path.stat().st_size != stats["bytes"] or sha256_file(path) != stats["sha256"]:
            raise ValueError("legacy split differs from manifest")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != stats["rows"]:
            raise ValueError("legacy row count differs")
        for row in rows:
            extract_features(row)
            game, family = row["source"]["game_hash"], row_family(row)
            protected.add(game)
            old_boards.add(family)
            groups.add(game, family)
    candidates, checked, filtered, source_manifest = collect_candidates(source, config)
    for row, family in candidates:
        groups.add(row["source"]["game_hash"], family)
    assigned = partition_groups(groups, protected, config["split_seed"], config["unseen_group_fractions"])
    splits = {name: [] for name in ("train", "dev", "test")}
    for row, _ in candidates:
        group, name = assigned[row["source"]["game_hash"]]
        row["group_id"] = group
        splits[name].append(row)
    if any(not values for values in splits.values()):
        raise ValueError("research splits must contain new candidate rows")
    game_sets = {name: {r["source"]["game_hash"] for r in rows} for name, rows in splits.items()}
    board_sets = {name: {row_family(r) for r in rows} for name, rows in splits.items()}
    overlap = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        overlap[a + "_" + b + "_games"] = len(game_sets[a] & game_sets[b])
        overlap[a + "_" + b + "_boards"] = len(board_sets[a] & board_sets[b])
    for name in ("dev", "test"):
        overlap["legacy_" + name + "_games"] = len(protected & game_sets[name])
        overlap["legacy_" + name + "_boards"] = len(old_boards & board_sets[name])
    if any(overlap.values()):
        raise ValueError("research or legacy leakage detected")
    small = nested_groups({r["group_id"] for r in splits["train"]}, config["split_seed"], config["small_train_fraction"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".jungle-research-", dir=output.parent) as temporary:
        staging = Path(temporary)
        stats = {name: write_split(staging / (name + ".jsonl"), rows) for name, rows in splits.items()}
        small_stats = write_split(staging / "small-train.jsonl", [r for r in splits["train"] if r["group_id"] in small])
        report = {"schema_version": 2, "dataset_schema": DATASET_SCHEMA, "adapter_version": ADAPTER_VERSION,
                  "dataset_id": config["dataset_id"], "config": config,
                  "source_manifest_sha256": sha256_file(source_manifest),
                  "legacy_manifest_sha256": sha256_file(legacy_manifest_path),
                  "legacy_games": len(protected), "checked_rows": checked, "candidate_rows": len(candidates),
                  "exclusion_counts_nonexclusive": dict(filtered), "common_global_columns": COMMON_GLOBAL_COLUMNS,
                  "grouping_with_legacy_anchors": groups.report(), "split_overlap": overlap,
                  "splits": stats, "small_train": small_stats,
                  "small_train_group_ids": sorted(small),
                  "split_method": "legacy-linked components forced train; unseen components seeded 70/15/15; nested small train",
                  "scope": "same external observation task; reserved test not for feature/config selection; sample graph isolation only"}
        (staging / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        if output.exists():
            raise ValueError("output appeared during preparation")
        staging.rename(output)
    return report
