"""确认边界的独立风险夹具；不读取真实标签，不启动模型或教师。"""
import json
import math
from pathlib import Path
import tempfile
import unittest

from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.search_leaf_labels import request_identity
from jungle_nnue.data.search_leaf_sampling import request
from jungle_nnue.engine.rules import initial_position
from jungle_nnue.leaf_transfer_confirmation import (FREEZE_SCHEMA, INPUTS, SEEDS,
    bound_inputs, cache, confirmed_rows, paired_comparison, score)


class LeafConfirmationTests(unittest.TestCase):
    def test_confident_wrong_counts_are_native_json_integers(self):
        measured = score([self.row("a")], [[.02, .95, .03]], [])
        counts = measured["teacher_modal_direction"]
        self.assertIs(type(counts["wrong_and_model_opposite_probability_at_least_0_9"]), int)
        self.assertEqual(json.loads(json.dumps(measured))["teacher_modal_direction"]["wrong_and_model_opposite_probability_at_least_0_9"], 1)

    def row(self, identifier, group="g", arm="O", weight=1., target=None, terminal=False):
        return {"id": identifier, "group_id": group, "arm": arm, "weight": weight,
            "target_wld": [1., 0., 0.] if target is None else target, "terminal": terminal}

    def test_scoring_preserves_explicit_weights_and_equal_component_mass(self):
        rows = [self.row("a", "a", weight=.9), self.row("b", "a", "L", .1),
                self.row("c", "b", weight=1.)]
        measured = score(rows, [[.8, .1, .1], [.2, .3, .5], [.5, .2, .3]], [])
        expected_a = -.9 * math.log(.8) - .1 * math.log(.2)
        self.assertAlmostEqual(measured["metrics"]["teacher_kl"], (expected_a - math.log(.5)) / 2)
        self.assertAlmostEqual(measured["strata"]["L"]["teacher_kl"], -math.log(.2))
        self.assertEqual([r["weight"] for r in rows], [.9, .1, 1.])

    def trials(self, left, right):
        return [{"condition": name, "seed": seed,
            "metrics": {"per_component": {g: {"teacher_kl": v} for g, v in values.items()}}}
            for name, series in (("first", left), ("second", right))
            for seed, values in zip(SEEDS, series)]

    def test_seed_average_precedes_component_resampling(self):
        trials = self.trials([{ "a": 3., "b": -3.}, {"a": 0., "b": 0.}, {"a": 0., "b": 0.}],
                             [{"a": 0., "b": 0.}] * 3)
        result = paired_comparison(trials, "first", "second", ("metrics",), "teacher_kl", .9875)
        self.assertEqual(result["components"], 2)
        self.assertEqual(result["component_differences"], {"a": 1., "b": -1.})
        self.assertEqual(result["mean_difference"], 0.)
        self.assertEqual(result["percentile_interval"], [-1., 1.])
        self.assertEqual(result["bootstrap_resamples"], 10000)

    def test_missing_paired_seed_or_component_is_rejected(self):
        trials = self.trials([{ "a": 1., "b": 2.}] * 3, [{"a": 0., "b": 0.}] * 3)
        with self.assertRaisesRegex(ValueError, "three frozen seeds"):
            paired_comparison(trials[:-1], "first", "second", ("metrics",), "teacher_kl", .9875)
        del trials[-1]["metrics"]["per_component"]["b"]
        with self.assertRaisesRegex(ValueError, "do not silently intersect"):
            paired_comparison(trials, "first", "second", ("metrics",), "teacher_kl", .9875)

    def test_unsupported_decision_slice_has_no_fabricated_interval(self):
        for values, components in (({}, 0), ({"a": 1.}, 1)):
            result = paired_comparison(self.trials([values] * 3, [values] * 3),
                "first", "second", ("metrics",), "teacher_kl", .9875)
            self.assertEqual(result["components"], components)
            self.assertIsNone(result["percentile_interval"])
            if not components:
                self.assertIsNone(result["mean_difference"])

    def test_decision_conversion_high_gap_and_inventory_gates(self):
        rows = [self.row("a", target=[0., 1., 0.]), self.row("b", target=[1., 0., 0.])]
        p = [[.7, .2, .1], [.1, .8, .1]]
        decision = {"children": ["a", "b"], "parent_utilities": [1., -1.],
                    "gap": 2., "same_inventory": True, "group_id": "g", "all_children_nonterminal": True}
        result = score(rows, p, [decision])
        self.assertEqual(result["same_inventory_decisions"]["teacher_utility_regret"], 2.)
        result = score(rows, p, [{**decision, "gap": .049999}, {**decision, "same_inventory": False}])
        self.assertEqual(result["decisions"]["decision_groups"], 1)
        self.assertEqual(result["same_inventory_decisions"]["decision_groups"], 0)
        result = score(rows, p, [{**decision, "gap": .05}])
        self.assertEqual(result["same_inventory_decisions"]["decision_groups"], 1)
        # Terminal members remain available, but do not change the primary regret scope.
        rows[0]["terminal"] = True
        result = score(rows, [[0., 1., 0.], [.1, .8, .1]], [{**decision, "all_children_nonterminal": False}])
        self.assertEqual(result["same_inventory_decisions"]["decision_groups"], 0)
        self.assertEqual(len(rows), 2)
        self.assertEqual(result["metrics"]["rows"], 1)

    def test_confirmed_rows_have_unit_component_mass_and_balanced_strata(self):
        p = initial_position().to_dict()
        candidates = [{"id": str(i), "episode_id": "a" if i < 4 else "b", "position": p,
            "kind": "anchor", "arm": arm, "parent_id": None, "move": None}
            for i, arm in enumerate(("O", "O", "L", "decision", "O"))]
        package = {"games": [{"id": e, "log": {"result": None}} for e in ("a", "b")],
            "split_plan": {"assignments": {e: {"role": "confirmation", "group_id": e} for e in ("a", "b")}},
            "decisions": []}
        identities = {c["id"]: "key" + c["id"] for c in candidates}
        responses = {identities[c["id"]]: {"id": c["id"], "state": {"side": p["side"]},
            "winner": None, "action": None, "search_stages": [{"values": {"white_wld": [.1, .7, .2]}}]}
            for c in candidates}
        rows, _ = confirmed_rows(package, candidates, responses, identities)
        self.assertEqual([r["weight"] for r in rows], [1/6, 1/6, 1/3, 1/3, 1.])
        self.assertAlmostEqual(sum(r["weight"] for r in rows if r["group_id"] == "a"), 1.)
        self.assertEqual(rows[0]["target_wld"], [.7, .1, .2])

    def test_cache_identity_covers_history_budget_mode_and_teacher(self):
        req = {"id": "a", "initial": {"side": 1}, "moves": [[1, 2]], "visits": 64, "mode": "root"}
        teacher = {"protocol": "p", "build": "b"}
        key = request_identity(req, teacher)
        self.assertEqual(key, request_identity({**req, "id": "other"}, teacher))
        for change in ({"moves": [[1, 2], [3, 4]]}, {"initial": {"side": -1}},
                       {"visits": 32}, {"mode": "recommend"}):
            self.assertNotEqual(key, request_identity({**req, **change}, teacher))
        self.assertNotEqual(key, request_identity(req, {**teacher, "build": "changed"}))

    def test_cached_target_must_match_bound_original_transport(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); p = initial_position().to_dict(); teacher = {"protocol": "p", "build": "b"}
            candidate = {"id": "o", "episode_id": "e", "slot": 0, "kind": "anchor",
                         "root_position": p, "position": p, "path": []}
            episode = {"id": "e", "log": {"initial": p, "moves": []}}
            package = {"games": [episode], "candidates": [candidate],
                "training_selection": {"candidate_ids": {"O": ["o"], "L": []}},
                "split_plan": {"assignments": {"e": {"role": "train", "group_id": "g"}}}}
            req = request(candidate, episode); key = request_identity(req, teacher)
            response = {"id": "o", "state": {"side": p["side"]}, "winner": None, "action": None,
                        "search_stages": [{"values": {"white_wld": [.2, .7, .1]}}]}
            payloads = {"cache_responses": {key: response}, "cache_identities": {"o": key},
                "cache_audit": {"ready_for_training": True, "independent_native_replay_audit": True,
                                "confirmation_scored": False}}
            cfg = {"inputs": {}}
            def write(name, value, jsonl=False):
                path = root / (name + ".json")
                path.write_text(json.dumps(value) + "\n" if jsonl else json.dumps(value))
                cfg["inputs"][name] = {"path": path.name, "sha256": sha256_file(path)}
            for name, value in payloads.items():
                write(name, value)
            write("cache_requests", req, True); write("cache_raw_responses", response, True)
            cached, transport = cache(root, cfg, package, teacher)
            self.assertEqual(set(cached), {key}); self.assertEqual(set(transport), {key})
            changed = json.loads(json.dumps(response)); changed["search_stages"][0]["values"]["white_wld"] = [.7, .2, .1]
            write("cache_responses", {key: changed})
            with self.assertRaisesRegex(ValueError, "original transport"):
                cache(root, cfg, package, teacher)
            write("cache_responses", {"board-only-key": response})
            write("cache_identities", {"o": "board-only-key"})
            with self.assertRaisesRegex(ValueError, "complete history/budget/teacher"):
                cache(root, cfg, package, teacher)

    def test_freeze_gate_precedes_confirmation_cache_and_model_reads(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); path = root / "freeze.json"
            conditions = dict(zip(("O", "L", "P", "PT", "CAP"), ("o", "l", "p", "pt", "cap")))
            freeze = {"schema": FREEZE_SCHEMA, "confirmation_opened": False, "seeds": SEEDS,
                      "conditions": conditions, "models": []}
            path.write_text(json.dumps(freeze))
            cfg = {"conditions": conditions, "seeds": SEEDS, "visits": 64, "min_components": 24,
                   "bootstrap": {"resamples": 10000, "seed": 1729},
                   "inputs": {k: {"path": "must-not-be-read.json", "sha256": "bad"} for k in INPUTS}}
            cfg["inputs"]["freeze"] = {"path": "freeze.json", "sha256": sha256_file(path)}
            with self.assertRaisesRegex(ValueError, "fifteen unique"):
                bound_inputs(root, cfg)
            freeze["confirmation_opened"] = True; path.write_text(json.dumps(freeze))
            cfg["inputs"]["freeze"]["sha256"] = sha256_file(path)
            with self.assertRaisesRegex(ValueError, "before confirmation"):
                bound_inputs(root, cfg)


if __name__ == "__main__":
    unittest.main()
