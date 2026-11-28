"""Deterministic consecutive complete-move observations from train/dev only."""

from collections import Counter, defaultdict
import json
from pathlib import Path

from ..accumulators import flip_board
from ..captures import DENS, RIVER, can_capture
from ..features import extract_features
from .development import sha256_file


def inspect_transition(before: dict, after: dict) -> dict:
    for row in (before, after):
        extract_features(row)
    a, b = before["source"], after["source"]
    if (a["game_hash"] != b["game_hash"] or before["group_id"] != after["group_id"]
            or b["turn_index"]-a["turn_index"] != 2):
        raise ValueError("not consecutive complete-move observations")
    board, following = before["board"], flip_board(after["board"])
    changes = [(i, p, q) for i, (p, q) in enumerate(zip(board, following)) if p != q]
    sources = [(i, p) for i, p, q in changes if p > 0 and q == 0]
    targets = [(i, p, q) for i, p, q in changes if q > 0 and p <= 0]
    if len(changes) != 2 or len(sources) != 1 or len(targets) != 1 or sources[0][1] != targets[0][2]:
        raise ValueError("consecutive observations are not a single piece move/capture")
    source, piece = sources[0]
    target, victim, _ = targets[0]
    if target == DENS[1] or target in RIVER and piece != 1:
        raise ValueError("move enters own den or non-rat enters water")
    if victim and not can_capture(board, source, target):
        raise ValueError("capture differs from the validated source geometry")
    dx, dy = target%7-source%7, target//7-source//7
    distance = abs(dx)+abs(dy)
    if dx and dy or distance not in (1, 3, 4):
        raise ValueError("unsupported move geometry")
    if distance > 1:
        step = (1 if dx > 0 else -1) if dx else (7 if dy > 0 else -7)
        if (piece not in (6, 7) or source in RIVER or target in RIVER
                or any(s not in RIVER or board[s] for s in range(source+step, target, step))):
            raise ValueError("jump has invalid river path or blocking piece")
    return {"source_square": source, "target_square": target, "piece": piece,
            "captured_piece": victim, "kind": "capture" if victim else "quiet",
            "jump": distance > 1}


def collect_segments(dataset: Path, expected_manifest_sha256: str) -> tuple[list, dict]:
    if sha256_file(dataset/"manifest.json") != expected_manifest_sha256:
        raise ValueError("dataset manifest changed")
    manifest = json.loads((dataset/"manifest.json").read_text())
    if manifest["dataset_id"] != "katago-none-research-v2" or any(manifest["split_overlap"].values()):
        raise ValueError("unsupported or overlapping data")
    segments, counts = [], {}
    for split in ("train", "dev"):
        stats = manifest["splits"][split]
        path = dataset/(split+".jsonl")
        if stats["path"] != path.name or path.stat().st_size != stats["bytes"] or sha256_file(path) != stats["sha256"]:
            raise ValueError("training/development file changed")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != stats["rows"]:
            raise ValueError("source row count differs")
        games = defaultdict(dict)
        duplicates = 0
        for row in sorted(rows, key=lambda r: (r["source"]["sha256"], r["source"]["row_zero_based"])):
            extract_features(row)
            game, turn = row["source"]["game_hash"], row["source"]["turn_index"]
            if type(turn) is not int or turn < 0:
                raise ValueError("invalid source turn index")
            previous = games[game].get(turn)
            if previous is not None:
                if any(previous[k] != row[k] for k in ("board", "common_globals", "group_id", "target_wld", "rules")):
                    raise ValueError("same game/turn has conflicting observations")
                duplicates += 1
            else:
                games[game][turn] = row
        split_segments, moves = [], []
        for game, turns in sorted(games.items()):
            ordered = [row for _, row in sorted(turns.items())]
            start = 0
            for end in range(1, len(ordered)+1):
                if end < len(ordered) and ordered[end]["source"]["turn_index"]-ordered[end-1]["source"]["turn_index"] == 2:
                    moves.append(inspect_transition(ordered[end-1], ordered[end]))
                    continue
                if end-start > 1:
                    split_segments.append({"split": split, "game_hash": game, "rows": ordered[start:end]})
                start = end
        segments.extend(split_segments)
        counts[split] = {"source_rows": len(rows), "duplicate_times_removed": duplicates,
                         "segments": len(split_segments), "transitions": len(moves),
                         "move_kinds": dict(Counter(m["kind"] for m in moves)),
                         "jumps": sum(m["jump"] for m in moves),
                         "source_sha256": stats["sha256"]}
    if not segments:
        raise ValueError("no consecutive development observations")
    return segments, {"splits": counts, "transitions": sum(s["transitions"] for s in counts.values()),
                      "segments": len(segments), "test_file_opened": False,
                      "scope": "consecutive complete source moves; geometry checked, full history/reachability not certified"}
