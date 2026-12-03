"""Synthetic risks for frozen public families and structural protection."""
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from jungle_nnue.data.katago_v201 import board_family
from jungle_nnue.data.recovery_isolation import build_protection
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.game import Game, position_hash
from jungle_nnue.engine.rules import Move, Position, Rules, initial_position, legal_moves, play


def family(position):
    return board_family(observation(position, check_terminal=False)["board"], 0, "draw", "none")


class RecoveryIsolationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config = {"historical_graph": self.write("graph-anchors.json.gz",
                {"edges": [], "historical_games": [], "nontraining_games": []}),
            "packages": [], "records": [], "path_sets": [],
            "mistboard_replays": self.write("mistboard-replays.jsonl", [], jsonl=True),
            "public_prefix_plies": 16}

    def write(self, relative, payload, *, jsonl=False):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if jsonl:
            raw = "".join(json.dumps(row, sort_keys=True) + "\n" for row in payload).encode()
        else:
            raw = json.dumps(payload, sort_keys=True).encode()
        if path.suffix == ".gz":
            raw = gzip.compress(raw, mtime=0)
        path.write_bytes(raw)
        return {"path": relative, "sha256": hashlib.sha256(raw).hexdigest()}

    def package(self, game, *, leaf=False):
        return {"schema": "jungle-search-leaf-candidates-v1" if leaf else
                    "jungle-standard-dataset-candidates-v1",
                "games": [{"id": "fixture-game", "log": game.to_dict()}],
                "candidates": [], **({"leaf_pools": []} if leaf else {})}

    def sparse(self):
        board = [0] * 63
        board[46] = 3
        board[16] = -4
        return Position(tuple(board), 1, 20, 0)

    def standard_history(self, turns=18):
        game = Game(initial_position())
        seen = {family(game.position)}
        for _ in range(turns):
            for move in legal_moves(game.position):
                child = play(game.position, move)
                if family(child) not in seen:
                    game.push(move)
                    seen.add(family(child))
                    break
            else:
                self.fail("fixture has no new board family")
        return game

    def test_public_families_include_zero_through_sixteen_and_no_later_states(self):
        game = self.standard_history()
        self.config["packages"] = [self.write("standard/package.json", self.package(game))]
        result = build_protection(self.root, self.config)
        expected = {family(position) for position in game.positions[:17]}
        self.assertEqual(set(result["public_families"]), expected)
        self.assertFalse(expected & set(result["blocked_families"]))
        self.assertIn(family(game.positions[17]), result["blocked_families"])
        self.assertIn(family(game.positions[18]), result["blocked_families"])
        self.assertEqual(result["schema"], "jungle-npz-protection-v1")
        self.assertEqual(result, build_protection(self.root, self.config))

    def test_public_requires_exact_standard_initial_and_never_expands_from_mistboard(self):
        game = Game(initial_position(Rules(401, 200)))
        game.push(legal_moves(game.position)[0])
        self.config["packages"] = [self.write("nonstandard/package.json", self.package(game))]
        mist = {"schema": "jungle-external-replay-v1", "source": "mistboard",
                "status": "final_metadata_conflict", "full_replay_verified": True,
                "log": self.standard_history().to_dict()}
        self.config["mistboard_replays"] = self.write("mistboard-replays.jsonl", [mist], jsonl=True)
        result = build_protection(self.root, self.config)
        self.assertEqual(result["public_families"], [])
        self.assertIn(family(initial_position()), result["blocked_families"])
        self.assertEqual(result["counts"]["mistboard_logs"], 1)

    def test_all_pool_paths_include_nonselected_intermediate_states_and_check_endpoint(self):
        game = Game(self.sparse())
        document = self.package(game, leaf=True)
        paths = [[[46, 45], [16, 15]], [[46, 47], [16, 9]]]
        leaves = []
        midpoints = []
        for path in paths:
            middle = play(game.position, Move(*path[0]))
            endpoint = play(middle, Move(*path[1]))
            midpoints.append(middle)
            leaves.append({"path": path, "position": endpoint.to_dict(),
                           "state_sha256": position_hash(endpoint)})
        document["leaf_pools"] = [{"episode_id": "fixture-game", "slot": 0,
                                  "selected": leaves[0]["state_sha256"], "leaves": leaves}]
        self.config["packages"] = [self.write("leaf/package.json", document)]
        result = build_protection(self.root, self.config)
        for midpoint in midpoints:
            self.assertIn(family(midpoint), result["blocked_families"])
        self.assertEqual(result["counts"]["pool_paths"], 2)
        self.assertEqual(result["counts"]["pool_path_states"], 4)
        document["leaf_pools"][0]["leaves"][1]["position"]["no_capture"] += 1
        self.config["packages"] = [self.write("leaf/package.json", document)]
        with self.assertRaisesRegex(ValueError, "endpoint differs"):
            build_protection(self.root, self.config)

    def test_public_family_exemption_never_unblocks_any_legacy_graph_game(self):
        game = self.standard_history()
        initial_family = family(game.positions[0])
        first, second = "a" * 32, "b" * 32
        graph = {"edges": [[first, initial_family], [second, initial_family]],
                 "historical_games": [first], "nontraining_games": []}
        self.config["historical_graph"] = self.write("graph-anchors.json.gz", graph)
        self.config["packages"] = [self.write("standard/package.json", self.package(game))]
        result = build_protection(self.root, self.config)
        self.assertEqual(result["blocked_games"], [first, second])
        self.assertIn(initial_family, result["public_families"])
        self.assertNotIn(initial_family, result["blocked_families"])

    def test_bound_input_and_referenced_match_game_changes_are_rejected(self):
        self.root.joinpath("mistboard-replays.jsonl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "input hash changed"):
            build_protection(self.root, self.config)
        self.config["mistboard_replays"] = self.write("mistboard-replays.jsonl", [], jsonl=True)
        binding = self.write("matches/game.json", {"log": Game(self.sparse()).to_dict()})
        self.config["records"] = [self.write("matches/result.json", {"games": [binding]})]
        self.root.joinpath(binding["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "input hash changed"):
            build_protection(self.root, self.config)

    def test_bound_game_logs_and_diagnostic_pvs_ignore_nonstructural_references(self):
        root = self.sparse()
        game = Game(root)
        game.push(Move(46, 45))
        game_binding = self.write("matches/game.json", {"log": game.to_dict(),
            "model": {"path": "never-read-model.pt"},
            "probabilities": {"path": "prepared/dev.jsonl"}})
        self.config["records"] = [self.write("matches/result.json", {"games": [game_binding],
            "labels": {"path": "confirmation/rows.jsonl"}})]
        middle = play(root, Move(46, 47))
        endpoint = play(middle, Move(16, 9))
        self.config["path_sets"] = [{"cases": self.write("diagnosis/cases.json",
            [{"id": "case", "position": root.to_dict(),
              "probabilities": {"path": "prepared/dev.jsonl"}}]),
            "tables": self.write("diagnosis/tables.json", [{"case": "case",
                "rows": [{"pv": [[46, 47], [16, 9]], "scores": {"path": "never-read.json"}}]}])}]
        result = build_protection(self.root, self.config)
        self.assertIn(family(middle), result["blocked_families"])
        self.assertIn(family(endpoint), result["blocked_families"])
        self.assertEqual(result["counts"]["match_logs"], 1)
        self.assertEqual(result["counts"]["diagnostic_path_states"], 2)
        self.assertIn(game_binding, result["inputs"])
        self.assertFalse(any("never-read" in item["path"] or "prepared" in item["path"]
                             or "confirmation" in item["path"] for item in result["inputs"]))


if __name__ == "__main__":
    unittest.main()
