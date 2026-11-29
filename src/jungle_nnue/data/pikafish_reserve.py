"""New reserved observations, isolated from every previously sampled source game."""

import json
import math
from pathlib import Path
import subprocess
import tempfile

from .development import collect_candidates, sha256_file
from .grouping import GameGroups
from .research import row_family, write_split
from ..features import extract_features


def read_split(path: Path, expected: dict) -> list:
    if path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
        raise ValueError("historical observations differ from manifest")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != expected["rows"]:
        raise ValueError("historical observation row count changed")
    for row in rows:
        extract_features(row)
        if row["target_wld"] not in ([1, 0, 0], [0, 1, 0], [0, 0, 1]) or not math.isfinite(row["weight"]) or row["weight"] <= 0:
            raise ValueError("invalid historical target or weight")
    return rows


def prepare_task(old_source: Path, new_source: Path, legacy: Path, previous: Path, output: Path) -> dict:
    if output.exists():
        raise ValueError("preserve existing prepared task")
    old_config = json.loads((old_source / "manifest.json").read_text())["config"]
    new_config = json.loads((new_source / "manifest.json").read_text())["config"]
    if old_config["dataset_id"] != "katago-none-research-v2" or new_config["dataset_id"] != "katago-none-pika-reserve-v1":
        raise ValueError("unexpected historical or reserved source")
    if {m["archive_member"] for m in json.loads((old_source / "manifest.json").read_text())["members"]} & {
            m["archive_member"] for m in json.loads((new_source / "manifest.json").read_text())["members"]}:
        raise ValueError("reserved NPZ members were previously used")
    groups, protected = GameGroups(), set()
    # Old source candidates include old test games solely as graph anchors. The
    # prepared historical test file and all historical model outputs stay unopened.
    old_candidates, old_checked, _, _ = collect_candidates(old_source, old_config)
    for row, family in old_candidates:
        game = row["source"]["game_hash"]
        protected.add(game)
        groups.add(game, family)
    del old_candidates
    legacy_manifest = json.loads((legacy / "manifest.json").read_text())
    previous_manifest = json.loads((previous / "manifest.json").read_text())
    if (legacy_manifest["dataset_id"] != "katago-none-development-v1"
            or previous_manifest["dataset_id"] != "katago-none-research-v2"):
        raise ValueError("unexpected parent dataset identity")
    training = {}
    for split in ("train", "dev"):
        for row in read_split(legacy / (split + ".jsonl"), legacy_manifest["splits"][split]):
            game = row["source"]["game_hash"]
            protected.add(game)
            groups.add(game, row_family(row))
        training[split] = read_split(previous / (split + ".jsonl"), previous_manifest["splits"][split])
    new_candidates, new_checked, filtered, _ = collect_candidates(new_source, new_config)
    for row, family in new_candidates:
        groups.add(row["source"]["game_hash"], family)
    components = groups.components()
    membership = {game: group for group, games in components.items() for game in games}
    known_sides = {}
    for split, rows in training.items():
        for row in rows:
            known_sides.setdefault(membership[row["source"]["game_hash"]], set()).add(split)
    bridges = {group for group, sides in known_sides.items() if len(sides) > 1}
    excluded_reserve = {group for group, games in components.items() if protected.intersection(games)}
    records, removed = {}, {}
    for split, rows in training.items():
        records[split] = []
        for row in rows:
            group = membership[row["source"]["game_hash"]]
            if group not in bridges:
                records[split].append({**row, "group_id": group})
        removed[split] = len(rows) - len(records[split])
    records["test"] = [{**row, "group_id": membership[row["source"]["game_hash"]]}
                       for row, _ in new_candidates if membership[row["source"]["game_hash"]] not in excluded_reserve]
    if any(not rows for rows in records.values()) or len({r["group_id"] for r in records["test"]}) < 32:
        raise ValueError("insufficient independently isolated reserved components")
    overlaps = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        for name, key in (("games", lambda r: r["source"]["game_hash"]), ("boards", row_family), ("groups", lambda r: r["group_id"])):
            overlaps[a + "_" + b + "_" + name] = len({key(r) for r in records[a]} & {key(r) for r in records[b]})
    if any(overlaps.values()) or protected.intersection(r["source"]["game_hash"] for r in records["test"]):
        raise ValueError("prepared adaptation task has overlapping observations")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pika-task-", dir=output.parent) as directory:
        staging = Path(directory)
        stats = {split: write_split(staging / (split + ".jsonl"), rows) for split, rows in records.items()}
        report = {"schema_version": 1, "dataset_id": "pikafish-task-v1",
            "dataset_schema": "jungle-observation-wld-v1", "splits": stats,
            "split_overlap": overlaps, "historical_anchor_games": len(protected),
            "historical_rows_checked": old_checked, "new_rows_checked": new_checked,
            "new_candidate_rows": len(new_candidates), "new_filtered_counts": dict(filtered),
            "excluded_new_rows_linked_to_history": len(new_candidates) - len(records["test"]),
            "new_graph_known_train_dev_bridge_components": sorted(bridges), "bridge_rows_removed": removed,
            "parent_manifest_sha256": sha256_file(previous / "manifest.json"),
            "legacy_manifest_sha256": sha256_file(legacy / "manifest.json"),
            "old_source_manifest_sha256": sha256_file(old_source / "manifest.json"),
            "new_source_manifest_sha256": sha256_file(new_source / "manifest.json"),
            "historical_test_file_opened": False, "reserved_model_evaluated": False,
            "scope": "known source-game/board-reflection graph isolation; historical candidates only anchors; no guarantee about unseen archive connections"}
        root = Path(__file__).resolve().parents[3]
        report["provenance"] = {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root)),
            "code_sha256": {name: sha256_file(root / name) for name in
                ("src/jungle_nnue/data/pikafish_reserve.py", "src/jungle_nnue/data/development.py",
                 "src/jungle_nnue/data/research.py", "src/jungle_nnue/data/katago_v201.py", "scripts/prepare_pikafish_task.py")}}
        (staging / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        staging.rename(output)
    return report
