"""Build frozen NPZ protection from bound structural evidence only.

Public families come exclusively from complete logs in the supplied standard
packages whose initial state equals the standard initial state field for field.
They exempt families, never raw game hashes. The scanner must exclude these
families from both supervision candidates and graph edges.
"""

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

from .katago_v201 import board_family
from ..engine.context import observation
from ..engine.game import GAME_SCHEMA, Game, position_hash
from ..engine.rules import Move, Position, initial_position, play

SCHEMA = "jungle-npz-protection-v1"
PACKAGE_SCHEMAS = {"jungle-standard-branches-v1",
                   "jungle-standard-dataset-candidates-v1",
                   "jungle-search-leaf-candidates-v1"}


def _hex(value, length):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{" + str(length) + r"}", value) is None:
        raise ValueError("invalid protection hash")
    return value


def _family(position):
    return board_family(observation(position, check_terminal=False)["board"], 0, "draw", "none")


def _list(value, name):
    if not isinstance(value, list):
        raise ValueError("expected structural list: " + name)
    return value


class _Protection:
    def __init__(self, root, prefix):
        self.root = Path(root).resolve()
        self.prefix = prefix
        self.standard_initial = initial_position().to_dict()
        self.games = set()
        self.families = set()
        self.public = set()
        self.bindings = {}
        self.counts = Counter()

    def read(self, binding, *, jsonl=False):
        relative = Path(binding["path"])
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("protection paths must be project-relative")
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("protection input resolves outside project")
        name = relative.as_posix()
        expected = _hex(binding["sha256"], 64)
        if name in self.bindings and self.bindings[name] != expected:
            raise ValueError("conflicting protection input bindings: " + name)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("protection input hash changed: " + name)
        if "bytes" in binding and binding["bytes"] != len(raw):
            raise ValueError("protection input size changed: " + name)
        self.bindings[name] = expected
        if path.suffix == ".gz":
            raw = gzip.decompress(raw)
        if jsonl:
            return [json.loads(line) for line in raw.splitlines() if line.strip()]
        return json.loads(raw)

    def position(self, record):
        position = Position.from_dict(record)
        self.families.add(_family(position))
        self.counts["explicit_positions"] += 1
        return position

    def log(self, record, *, public=False):
        if record.get("schema") != GAME_SCHEMA:
            raise ValueError("unsupported protection game log")
        states = Game.replay(record).positions
        self.families.update(_family(position) for position in states)
        self.counts["replayed_logs"] += 1
        self.counts["replayed_log_states"] += len(states)
        if public and record["initial"] == self.standard_initial:
            self.public.update(_family(position) for position in states[:self.prefix + 1])
            self.counts["public_standard_logs"] += 1
        return states

    def graph(self, document):
        edges = _list(document["edges"], "graph edges")
        for edge in edges:
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise ValueError("invalid protection graph edge")
            self.games.add(_hex(edge[0], 32))
            self.families.add(_hex(edge[1], 64))
        for name in ("historical_games", "nontraining_games"):
            self.games.update(_hex(game, 32) for game in _list(document.get(name, []), name))
        self.counts["graph_edges"] = len(edges)
        self.counts["graph_games"] = len(self.games)
        self.counts["graph_families"] = len(self.families)

    def branch(self, root, branch, *, pool=False):
        state = root
        self.families.add(_family(state))
        for move in _list(branch["path"], "branch path"):
            if not isinstance(move, list) or len(move) != 2:
                raise ValueError("invalid protection path move")
            state = play(state, Move(*move))
            self.families.add(_family(state))
            self.counts["pool_path_states" if pool else "candidate_path_states"] += 1
        if state.to_dict() != branch["position"]:
            raise ValueError("protected branch endpoint differs from complete path")
        if "state_sha256" in branch and position_hash(state) != branch["state_sha256"]:
            raise ValueError("protected branch state hash differs")
        self.counts["pool_paths" if pool else "candidate_paths"] += 1

    def package(self, document):
        schema = document.get("schema")
        if schema not in PACKAGE_SCHEMAS:
            raise ValueError("unsupported protection package schema")
        episodes = {}
        key = "paths" if schema == "jungle-standard-branches-v1" else "games"
        for episode in _list(document[key], key):
            identifier = episode["id"]
            if identifier in episodes:
                raise ValueError("duplicate protection episode id")
            episodes[identifier] = self.log(episode["log"], public=True)
            self.counts["package_logs"] += 1
        for candidate in _list(document["candidates"], "package candidates"):
            self.position(candidate["position"])
            if "history" in candidate:
                states = self.log(candidate["history"], public=True)
                if states[-1].to_dict() != candidate["position"]:
                    raise ValueError("protected candidate history endpoint differs")
                self.counts["candidate_histories"] += 1
            if "path" in candidate:
                root = self.root_state(episodes, candidate)
                if candidate["root_position"] != root.to_dict():
                    raise ValueError("protected candidate root differs from episode")
                self.branch(root, candidate)
            self.counts["package_candidates"] += 1
        if schema == "jungle-search-leaf-candidates-v1":
            for pool in _list(document["leaf_pools"], "leaf pools"):
                root = self.root_state(episodes, pool)
                for leaf in _list(pool["leaves"], "pool leaves"):
                    self.branch(root, leaf, pool=True)
                self.counts["leaf_pools"] += 1
        self.counts["packages"] += 1

    @staticmethod
    def root_state(episodes, item):
        states = episodes.get(item["episode_id"])
        slot = item["slot"]
        if states is None or type(slot) is not int or not 0 <= slot < len(states):
            raise ValueError("protected path slot outside source episode")
        return states[slot]

    def records(self, document):
        # Follow only the explicitly bound game inventory. Search scores, model
        # metadata, probabilities and arbitrary file references are not visited.
        for game in _list(document["games"], "match games"):
            if "path" in game or "sha256" in game:
                game = self.read({"path": game["path"], "sha256": game["sha256"]})
                self.counts["referenced_game_files"] += 1
            log = game if game.get("schema") == GAME_SCHEMA else game["log"]
            self.log(log)
            self.counts["match_logs"] += 1
        self.counts["record_sets"] += 1

    def paths(self, cases, tables):
        positions = {}
        for case in _list(cases, "diagnostic cases"):
            if case["id"] in positions:
                raise ValueError("duplicate protection case id")
            positions[case["id"]] = self.position(case["position"])
            self.counts["diagnostic_cases"] += 1
        for table in _list(tables, "diagnostic tables"):
            if table["case"] not in positions:
                raise ValueError("protected PV has no source case")
            for row in _list(table["rows"], "diagnostic rows"):
                state = positions[table["case"]]
                for move in _list(row["pv"], "diagnostic PV"):
                    if not isinstance(move, list) or len(move) != 2:
                        raise ValueError("invalid protection PV move")
                    state = play(state, Move(*move))
                    self.families.add(_family(state))
                    self.counts["diagnostic_path_states"] += 1
                self.counts["diagnostic_paths"] += 1
        self.counts["path_sets"] += 1

    def mistboard(self, records):
        for record in records:
            if (record.get("schema") != "jungle-external-replay-v1"
                    or record.get("source") != "mistboard"
                    or record.get("full_replay_verified") is not True):
                raise ValueError("Mistboard protection requires complete verified replay")
            # A final metadata conflict does not erase the verified board history.
            self.log(record["log"])
            self.counts["mistboard_logs"] += 1


def build_protection(root, config):
    """Return deterministic protection identities without modifying inputs.

    config contains historical_graph, packages, records, path_sets,
    mistboard_replays (each file bound by project-relative path and SHA256), and
    public_prefix_plies=16. Dynamic match game files are checked and recorded too.
    Only structural fields are inspected; no prepared split or model is opened.
    """
    prefix = config["public_prefix_plies"]
    if type(prefix) is not int or prefix != 16:
        raise ValueError("public protection prefix must be the frozen 16 plies")
    protection = _Protection(root, prefix)
    protection.graph(protection.read(config["historical_graph"]))
    for item in _list(config["packages"], "package inputs"):
        protection.package(protection.read(item))
    for item in _list(config["records"], "record inputs"):
        protection.records(protection.read(item))
    for item in _list(config["path_sets"], "path set inputs"):
        protection.paths(protection.read(item["cases"]), protection.read(item["tables"]))
    protection.mistboard(protection.read(config["mistboard_replays"], jsonl=True))
    protection.counts["families_before_public_exception"] = len(protection.families)
    protection.families.difference_update(protection.public)
    protection.counts.update({"blocked_games": len(protection.games),
                              "blocked_families": len(protection.families),
                              "public_families": len(protection.public),
                              "input_files": len(protection.bindings)})
    return {"schema": SCHEMA, "blocked_games": sorted(protection.games),
            "blocked_families": sorted(protection.families),
            "public_families": sorted(protection.public),
            "inputs": [{"path": path, "sha256": digest}
                       for path, digest in sorted(protection.bindings.items())],
            "counts": dict(sorted(protection.counts.items())),
            "scope": "All legacy graph games/families and supplied complete structural histories, "
                     "including all search-pool paths and metadata-quarantined Mistboard logs. "
                     "Only standard-package logs with the exact standard initial state supply "
                     "the frozen 0..16-ply public family list; the scanner must omit those "
                     "families from supervision and union edges, without exempting blocked games. "
                     "Legacy graph covers prior eligible candidates only, not all old NPZ rows. "
                     "No prepared split labels, model files or predictions are inspected."}
