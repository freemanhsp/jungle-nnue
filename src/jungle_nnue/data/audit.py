"""Audit observations and candidate cohorts without selecting a formal ruleset."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from .katago_v201 import ADAPTER_VERSION, COMMON_GLOBAL_COLUMNS, DataFormatError, Observation, decode_row, iter_npz_rows, render_board


def validate_config(config: dict) -> None:
    expected = {"schema_version", "max_rows_per_file", "examples_per_profile",
                "exclude_hit_turn_limit", "require_standard_inventory", "require_main_game", "profiles"}
    if not isinstance(config, dict) or set(config) != expected or config["schema_version"] != 1:
        raise ValueError("unsupported audit configuration schema")
    for key in ("max_rows_per_file", "examples_per_profile"):
        if type(config[key]) is not int or not 0 < config[key] <= (100000 if key == "max_rows_per_file" else 20):
            raise ValueError(f"invalid {key}")
    for key in ("exclude_hit_turn_limit", "require_standard_inventory", "require_main_game"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    profiles = config["profiles"]
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("profiles must be a nonempty list")
    names = set()
    for profile in profiles:
        if not isinstance(profile, dict) or set(profile) != {"name", "scoring", "draw", "loop"}:
            raise ValueError("invalid profile fields")
        if (not isinstance(profile["name"], str) or not profile["name"]
                or profile["name"] in names or type(profile["scoring"]) is not int
                or profile["scoring"] not in range(4) or profile["draw"] not in ("draw", "count", "weight")
                or profile["loop"] not in ("none", "seventhree", "repeatend", "twoone", "fivetwo")):
            raise ValueError("invalid or duplicate profile")
        names.add(profile["name"])


class _Groups:
    """Connect games sharing any board/reflection family, conservatively."""

    def __init__(self):
        self.parent: dict[str, str] = {}
        self.sizes: dict[str, int] = {}
        self.board_owner: dict[str, str] = {}
        self.game_rows: Counter = Counter()
        self.board_rows: Counter = Counter()
        self.shared_board_links = 0

    def _find(self, game: str) -> str:
        root = game
        while self.parent[root] != root:
            root = self.parent[root]
        while game != root:
            parent = self.parent[game]
            self.parent[game] = root
            game = parent
        return root

    def add(self, game: str, board: str) -> None:
        if game not in self.parent:
            self.parent[game] = game
            self.sizes[game] = 1
        if board in self.board_owner:
            other = self.board_owner[board]
            if other != game:
                self.shared_board_links += 1
            first, second = self._find(game), self._find(other)
            if first != second:
                if self.sizes[first] < self.sizes[second]:
                    first, second = second, first
                self.parent[second] = first
                self.sizes[first] += self.sizes.pop(second)
        else:
            self.board_owner[board] = game
        self.game_rows[game] += 1
        self.board_rows[board] += 1

    def report(self) -> dict:
        rows: Counter = Counter()
        games: Counter = Counter()
        for game, count in self.game_rows.items():
            root = self._find(game)
            rows[root] += count
            games[root] += 1
        total = sum(rows.values())
        return {
            "unique_games": len(self.game_rows), "board_reflection_families": len(self.board_rows),
            "repeated_board_family_rows": sum(c - 1 for c in self.board_rows.values()),
            "cross_game_board_links": self.shared_board_links,
            "connected_components": len(rows),
            "largest_component_rows": max(rows.values(), default=0),
            "largest_component_fraction": max(rows.values(), default=0) / total if total else 0,
            "largest_component_games": max(games.values(), default=0),
            "top_component_row_counts": sorted(rows.values(), reverse=True)[:10],
            "scope": "sample only; board-only grouping includes x-reflection and ignores history/context, conservatively",
        }


class _Stats:
    def __init__(self):
        self.rows = 0
        self.labels: Counter = Counter()
        self.pieces: Counter = Counter()
        self.flags: Counter = Counter()
        self.weight_sum = 0.0
        self.utility_min = None
        self.utility_max = None
        self.groups = _Groups()

    def add(self, obs: Observation, raw_globals: tuple[float, ...]) -> None:
        self.rows += 1
        label = next((name for i, name in enumerate(("win", "loss", "no_result"))
                      if abs(obs.outcome[i] - 1) < 1e-6 and sum(abs(obs.outcome[j]) for j in range(3) if j != i) < 1e-6), "soft")
        self.labels[label] += 1
        self.pieces[sum(piece != 0 for piece in obs.board)] += 1
        self.weight_sum += obs.row_weight
        utility = obs.draw_utility
        self.utility_min = utility if self.utility_min is None else min(self.utility_min, utility)
        self.utility_max = utility if self.utility_max is None else max(self.utility_max, utility)
        for key, condition in (
            ("utility_exact_zero", utility == 0),
            ("utility_abs_at_most_0_05", abs(utility) <= 0.05),
            ("history_nonempty", any(obs.history)),
            ("preanalysis_result_present", any(obs.preanalysis_result[1:4])),
            ("asymmetric_search_context", bool(raw_globals[23])),
            ("maxmoves_enabled", bool(raw_globals[8])),
            ("no_capture_limit_enabled", bool(raw_globals[15])),
            ("hit_turn_limit", obs.hit_turn_limit),
            ("zero_visits", obs.visits == 0),
            ("den_occupied", bool(obs.board[3] or obs.board[59])),
        ):
            self.flags[key] += int(condition)
        self.groups.add(obs.game_hash, obs.board_family())

    def report(self) -> dict:
        return {"rows": self.rows, "final_targets": dict(sorted(self.labels.items())),
                "piece_count": {str(k): v for k, v in sorted(self.pieces.items())},
                "flags": dict(sorted(self.flags.items())), "row_weight_sum": self.weight_sum,
                "draw_utility_range": [self.utility_min, self.utility_max],
                "grouping": self.groups.report()}


def audit_dataset(paths: list[Path], config: dict) -> tuple[dict, list[dict]]:
    validate_config(config)
    if not paths or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("provide nonempty, distinct sample paths")
    profiles = {p["name"]: _Stats() for p in config["profiles"]}
    cohort_exclusions = {p["name"]: Counter() for p in config["profiles"]}
    examples: list[dict] = []
    example_counts: Counter = Counter()
    errors: Counter = Counter()
    error_examples = []
    files = []
    file_games = []
    stages: Counter = Counter()
    rules: Counter = Counter()
    inventory: Counter = Counter()
    target_origins: Counter = Counter()
    checked = valid = 0
    for path in paths:
        counts: Counter = Counter()
        file_profiles: Counter = Counter()
        games = set()
        for index, raw in iter_npz_rows(path, max_rows=config["max_rows_per_file"]):
            checked += 1
            counts["checked_rows"] += 1
            try:
                obs = decode_row(raw)
            except DataFormatError as error:
                errors[error.code] += 1
                counts["invalid_rows"] += 1
                if len(error_examples) < 20:
                    error_examples.append({"file": path.name, "row": index, "error": str(error)})
                continue
            valid += 1
            counts["valid_rows"] += 1
            stages[obs.stage] += 1
            rules[(obs.scoring, obs.draw, obs.loop, obs.stage)] += 1
            inventory["standard" if obs.standard_inventory else "multiple_same_kind"] += 1
            target_origins[obs.target_origin] += 1
            games.add(obs.game_hash)
            matched = []
            for profile in config["profiles"]:
                name = profile["name"]
                if (obs.stage != 0
                        or (obs.scoring, obs.draw, obs.loop) != (profile["scoring"], profile["draw"], profile["loop"])):
                    continue
                reasons = []
                if obs.row_weight <= 0:
                    reasons.append("nonpositive_weight")
                if config["exclude_hit_turn_limit"] and obs.hit_turn_limit:
                    reasons.append("hit_turn_limit")
                if config["require_standard_inventory"] and not obs.standard_inventory:
                    reasons.append("nonstandard_inventory")
                if config["require_main_game"] and obs.target_origin != "main_game":
                    reasons.append("side_search_target")
                cohort_exclusions[name].update(reasons)
                if reasons:
                    continue
                profiles[name].add(obs, raw.globals)
                file_profiles[name] += 1
                if example_counts[name] < config["examples_per_profile"]:
                    matched.append(name)
                    example_counts[name] += 1
            if obs.stage == 1 and not example_counts["stage1"]:
                matched.append("stage1_excluded_example")
                example_counts["stage1"] += 1
            if not obs.standard_inventory and not example_counts["inventory"]:
                matched.append("nonstandard_inventory_example")
                example_counts["inventory"] += 1
            if matched:
                examples.append({
                    "source_file": path.name, "source_row_zero_based": index, "profiles": matched,
                    "observation": asdict(obs), "board_display": render_board(obs.board),
                    "raw_global_input": raw.globals, "raw_global_targets": raw.targets,
                })
        # Only the small inspected NPZ is hashed, never the full 12.63 GB archive.
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(2**20), b""):
                digest.update(block)
        files.append({"name": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest(),
                      **dict(counts), "distinct_games": len(games), "profile_rows": dict(file_profiles)})
        file_games.append(games)
    overlap = [{"first": paths[i].name, "second": paths[j].name,
                "shared_games": len(file_games[i] & file_games[j])}
               for i in range(len(paths)) for j in range(i + 1, len(paths))]
    report = {
        "schema_version": 1, "adapter_version": ADAPTER_VERSION, "sample_only": True,
        "config": config, "files": files, "checked_rows": checked, "valid_observation_rows": valid,
        "invalid_rows": checked - valid, "invalid_reasons": dict(sorted(errors.items())),
        "invalid_examples": error_examples, "stages": {str(k): v for k, v in sorted(stages.items())},
        "rule_stage_counts": [{"scoring": k[0], "draw": k[1], "loop": k[2], "stage": k[3], "rows": v}
                              for k, v in sorted(rules.items())],
        "file_game_overlap": overlap, "profiles": {name: stats.report() for name, stats in profiles.items()},
        "inventory_counts": dict(inventory), "target_origin_counts": dict(target_origins),
        "profile_exclusions": {name: dict(counts) for name, counts in cohort_exclusions.items()},
        "examples_count": len(examples), "common_global_columns": COMMON_GLOBAL_COLUMNS,
        "limitations": [
            "Observation validation is not a complete legal-state or trajectory verification.",
            "The preserved history planes do not reconstruct full move/hash history or attachment rule 17-5.",
            "SEVENTHREE is the source rule, not certification of attachment 7-3 equivalence.",
            "Targets 0:3 are player-relative final value targets; noResult is not universally a draw.",
            "A row cap checks only a prefix; no claim is made about unread payloads.",
            "Board-only component groups are conservative and only cover inspected samples.",
            "No formal dataset split, training, engine run, or playing-strength evaluation was performed.",
        ],
    }
    return report, examples
