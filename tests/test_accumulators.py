"""Independent risks: unclipped state, perspective, remote relations, undo and data boundary."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from jungle_nnue.accumulators import DualViewAccumulator, SingleViewAccumulator, flip_board, flip_id
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.transitions import collect_segments, inspect_transition
from jungle_nnue.features import FEATURE_SCHEMA, F2_FEATURE_SCHEMA, SHARED_FEATURE_SCHEMA, FEATURE_LAYOUTS
from jungle_nnue.inference import CPUModel, MODEL_SCHEMAS
from test_capture_features import position


def model(schema=FEATURE_SCHEMA):
    count, _ = FEATURE_LAYOUTS[schema]
    return CPUModel({"schema": MODEL_SCHEMAS[schema], "feature_schema": schema,
                     "rules": {"scoring": 0, "draw": "draw", "loop": "none"},
                     "classes": ["win", "loss", "draw"], "activation": "clip_0_1",
                     "source_dtype": "float32", "hidden": 2,
                     "weights": {"pieces": [[((i*7+j*3)%11-5)/20 for j in range(2)] for i in range(count)],
                                 "hidden_bias": [.1, .2], "context": [[.5]+[0]*16, [0]*17],
                                 "output": [[1, -.5], [-1, .3], [.1, .2]], "output_bias": [0, .1, -.1]}})


def following(fixed):
    row = copy.deepcopy(fixed)
    row["board"] = list(flip_board(fixed["board"]))
    return row


class AccumulatorTests(unittest.TestCase):
    def assert_prediction(self, cache, cpu, row):
        self.assertLess(max(abs(a-b) for a, b in zip(cache.predict(), cpu.predict(row))), 1e-12)

    def test_unclipped_value_and_current_perspective_match_hand_softmax(self):
        cpu = model()
        cpu.pieces = [[0, 0] for _ in cpu.pieces]
        cpu.hidden_bias = [-3, 0]
        cpu.pieces[7] = [2, 0]
        cpu.pieces[8] = [4, 0]
        cpu.pieces[flip_id(8, FEATURE_SCHEMA)] = [3.25, 0]
        cpu.output, cpu.output_bias = [[1, 0], [-1, 0], [0, 0]], [0, 0, 0]
        first = position([(0, 1, 1)])
        next_row = following(position([(1, 1, 1)]))
        expected = [math.exp(.25), math.exp(-.25), 1]
        expected = [v/sum(expected) for v in expected]
        for cache in (SingleViewAccumulator(cpu), DualViewAccumulator(cpu), DualViewAccumulator(cpu, incremental=False)):
            cache.reset(first)
            self.assertEqual(cache.frame.accumulations[0][0], -1)
            cache.push(next_row)
            self.assertLess(max(abs(a-b) for a, b in zip(cache.predict(), expected)), 1e-12)
        self.assertEqual(flip_board(flip_board(first["board"])), tuple(first["board"]))

    def test_capture_undo_branch_and_bad_input_preserve_complete_snapshot(self):
        cpu = model()
        first = position([(0, 1, 1), (1, 1, -8)])
        captured = following(position([(1, 1, 1)]))
        captured["common_globals"][0] = .25
        branch = following(position([(0, 2, 1), (1, 1, -8)]))
        for cache in (SingleViewAccumulator(cpu), DualViewAccumulator(cpu)):
            cache.reset(first)
            root = cache.frame
            cache.push(captured)
            self.assert_prediction(cache, cpu, captured)
            self.assertIs(cache.pop(), root)
            self.assert_prediction(cache, cpu, first)
            bad = copy.deepcopy(branch)
            bad["common_globals"][0] = float("nan")
            with self.assertRaises(ValueError):
                cache.push(bad)
            self.assertIs(cache.frame, root)
            cache.push(branch)
            self.assert_prediction(cache, cpu, branch)
            cache.pop()
            with self.assertRaises(ValueError):
                cache.pop()
            self.assertIs(cache.frame, root)

    def test_moving_rat_changes_remote_lion_relation_in_both_schemas(self):
        first = position([(0, 4, 7), (3, 4, -2), (1, 4, 1)])
        cleared = following(position([(0, 4, 7), (3, 4, -2), (1, 5, 1)]))
        for schema, first_id, second_id in ((SHARED_FEATURE_SCHEMA, 1121, 1057),
                                            (F2_FEATURE_SCHEMA, 1606, 1102)):
            cpu = model(schema)
            cache = DualViewAccumulator(cpu)
            cache.reset(first)
            self.assertNotIn(first_id, cache.frame.indices[0])
            update = cache.push(cleared)
            self.assertEqual(update.piece_rows, 4)
            self.assertEqual(update.relation_rows, 2)
            self.assertIn(first_id, cache.frame.indices[0])
            self.assertIn(second_id, cache.frame.indices[1])
            self.assert_prediction(cache, cpu, cleared)

    def test_two_phase_transition_geometry_and_gap_are_explicit(self):
        first = position([(0, 1, 1)])
        next_row = following(position([(1, 1, 1)]))
        for row, turn in ((first, 0), (next_row, 2)):
            row.update(group_id="g", source={"game_hash": "g", "turn_index": turn})
        self.assertEqual(inspect_transition(first, next_row),
                         {"source_square": 7, "target_square": 8, "piece": 1,
                          "captured_piece": 0, "kind": "quiet", "jump": False})
        next_row["source"]["turn_index"] = 1
        with self.assertRaises(ValueError):
            inspect_transition(first, next_row)
        blocked = position([(0, 4, 7), (3, 4, -2), (1, 4, 1)])
        jumped = following(position([(3, 4, 7), (1, 4, 1)]))
        for row, turn in ((blocked, 0), (jumped, 2)):
            row.update(group_id="g", source={"game_hash": "g", "turn_index": turn})
        with self.assertRaises(ValueError):
            inspect_transition(blocked, jumped)

    def test_training_views_work_without_test_and_deduplicate_source_times(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {"dataset_id": "katago-none-research-v2", "split_overlap": {"games": 0},
                        "splits": {"test": {"path": "must-not-open.jsonl"}}}
            for split in ("train", "dev"):
                a, b = position([(0, 1, 1)]), following(position([(1, 1, 1)]))
                for row, turn in ((a, 0), (b, 2)):
                    row.update(group_id=split, target_wld=[1, 0, 0],
                               source={"game_hash": split, "turn_index": turn,
                                       "sha256": split, "row_zero_based": turn})
                rows = [a, b, copy.deepcopy(a)] if split == "train" else [a, b]
                path = root/(split+".jsonl")
                path.write_text("".join(json.dumps(r)+"\n" for r in rows))
                manifest["splits"][split] = {"path": path.name, "bytes": path.stat().st_size,
                                            "sha256": sha256_file(path), "rows": len(rows)}
            (root/"manifest.json").write_text(json.dumps(manifest))
            segments, info = collect_segments(root, sha256_file(root/"manifest.json"))
            self.assertEqual(len(segments), 2)
            self.assertEqual(info["transitions"], 2)
            self.assertEqual(info["splits"]["train"]["duplicate_times_removed"], 1)
            self.assertFalse(info["test_file_opened"])


if __name__ == "__main__":
    unittest.main()
