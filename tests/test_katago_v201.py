"""Small handwritten observations; no downloaded data or training required."""

from dataclasses import replace
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

from jungle_nnue.data.audit import audit_dataset
from jungle_nnue.data.katago_v201 import DataFormatError, RawRow, decode_row, iter_npz_rows, render_board


def packed_planes(extra=None):
    planes = {0: [(x, y) for y in range(9) for x in range(7)],
              17: [(3, 8)], 18: [(3, 0)], 19: [(3, 7), (2, 8), (4, 8)],
              20: [(3, 1), (2, 0), (4, 0)],
              21: [(x, y) for y in (3, 4, 5) for x in (1, 2, 4, 5)],
              6: [(1, 7)], 13: [(5, 1)]}
    planes.update(extra or {})
    data = bytearray(528)
    for channel, squares in planes.items():
        for x, y in squares:
            index = y * 9 + x
            data[channel * 11 + index // 8] |= 1 << (7 - index % 8)
    return bytes(data)


def raw_row(extra=None):
    globals_ = [0.0] * 64
    targets = [0.0] * 64
    globals_[1] = 1.0
    targets[0:3] = (0.0, 1.0, 0.0)
    targets[16:19] = (0.6, 0.3, 0.1)
    targets[25] = 1.0
    targets[33] = 1.0
    targets[41:47] = (1, 2, 3, 4, 5, 6)
    targets[51] = 10
    targets[57] = 0.25
    targets[60] = 200
    targets[63] = 1
    return RawRow(packed_planes(extra), tuple(globals_), tuple(targets))


def npy(shape, dtype, payload, *, order=False):
    header = repr({"descr": dtype, "fortran_order": order, "shape": shape}).encode("latin1") + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + payload


def write_npz(path, rows, *, overrides=None):
    n = len(rows)
    arrays = {
        "binaryInputNCHWPacked": npy((n, 48, 11), "|u1", b"".join(r.packed for r in rows)),
        "globalInputNC": npy((n, 64), "<f4", b"".join(struct.pack("<64f", *r.globals) for r in rows)),
        "globalTargetsNC": npy((n, 64), "<f4", b"".join(struct.pack("<64f", *r.targets) for r in rows)),
    }
    arrays.update(overrides or {})
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in arrays.items():
            archive.writestr(name, payload)


class AdapterTests(unittest.TestCase):
    def test_piece_coordinates_view_and_target_semantics(self):
        obs = decode_row(raw_row({1: [(1, 3)]}))
        self.assertEqual(obs.board[22], 1)  # own rat at x1,y3
        self.assertEqual(obs.board[50], 6)  # own tiger at x1,y7
        self.assertEqual(obs.board[12], -5)  # opponent leopard at x5,y1
        self.assertEqual(sum(piece != 0 for piece in obs.board), 3)
        self.assertEqual(obs.outcome, (0, 1, 0))
        self.assertEqual(obs.search_target, (0.6, 0.3, 0.1))
        self.assertEqual(obs.raw_nn_winloss, 0.25)
        self.assertEqual(obs.game_hash, '00003000008000010000600001400004')
        self.assertIn('y7: . T . . . . .', render_board(obs.board))
        # Canonical input must not be flipped a second time or silently repaired.
        with self.assertRaisesRegex(DataFormatError, "terrain_orientation"):
            decode_row(raw_row({17: [(3, 0)], 18: [(3, 8)]}))

    def test_bit_padding_overlap_and_water_fail_independently(self):
        raw = raw_row()
        corrupted = bytearray(raw.packed)
        corrupted[10] |= 1  # a padding bit, not any board square
        cases = [replace(raw, packed=bytes(corrupted)),
                 raw_row({1: [(1, 7)]}), raw_row({2: [(1, 3)]}),
                 raw_row({6: [(7, 7)]})]
        for row, code in zip(cases, ("packed_padding", "piece_overlap", "nonrat_in_river", "off_board_plane")):
            with self.subTest(code=code), self.assertRaisesRegex(DataFormatError, code):
                decode_row(row)

    def test_rule_flags_and_partial_history_are_preserved(self):
        raw = raw_row({22: [(1, 7)], 23: [(2, 7)], 29: [(5, 1)]})
        globals_ = list(raw.globals)
        globals_[7] = 1
        globals_[27] = 1
        globals_[31] = 1
        globals_[25] = -0.4
        obs = decode_row(replace(raw, globals=tuple(globals_)))
        self.assertEqual((obs.scoring, obs.draw, obs.loop), (2, "weight", "fivetwo"))
        self.assertEqual(obs.history[:2], ((50,), (51,)))
        self.assertEqual(obs.history[7], (12,))
        self.assertEqual(obs.draw_utility, -0.4)
        globals_[30] = 1
        with self.assertRaisesRegex(DataFormatError, "rule_flags"):
            decode_row(replace(raw, globals=tuple(globals_)))
        with self.assertRaisesRegex(DataFormatError, "history_plane"):
            decode_row(raw_row({23: [(1, 7)]}))

    def test_stage1_keeps_selected_piece_but_requires_own_piece(self):
        raw = raw_row({38: [(1, 7)]})
        globals_ = list(raw.globals)
        globals_[0] = 1
        obs = decode_row(replace(raw, globals=tuple(globals_)))
        self.assertEqual((obs.stage, obs.chosen_square), (1, 50))
        with self.assertRaisesRegex(DataFormatError, "chosen_piece"):
            decode_row(replace(raw_row({38: [(5, 1)]}), globals=tuple(globals_)))

    def test_invalid_numeric_targets_are_rejected(self):
        raw = raw_row()
        for column, value, code in ((0, 0.2, "value_distribution"), (25, -1, "value_range"),
                                    (41, 0.5, "integer_field"), (57, math.nan, "nonfinite")):
            targets = list(raw.targets)
            targets[column] = value
            with self.subTest(column=column), self.assertRaisesRegex(DataFormatError, code):
                decode_row(replace(raw, targets=tuple(targets)))

    def test_board_family_includes_mirror_and_excludes_context(self):
        first = decode_row(raw_row())
        reflected = decode_row(raw_row({6: [(5, 7)], 13: [(1, 1)]}))
        self.assertEqual(first.board_family(), reflected.board_family())
        raw = raw_row()
        globals_ = list(raw.globals)
        globals_[25] = 0.75
        self.assertEqual(first.board_family(), decode_row(replace(raw, globals=tuple(globals_))).board_family())

    def test_random_opening_multiplicity_is_readable_and_separate_from_inventory(self):
        obs = decode_row(raw_row({6: [(1, 7), (2, 7)]}))
        self.assertEqual((obs.board[50], obs.board[51]), (6, 6))
        self.assertFalse(obs.standard_inventory)
        self.assertTrue(decode_row(raw_row()).standard_inventory)

    def test_streaming_container_rejects_unsupported_and_truncated_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.npz"
            raw = raw_row()
            write_npz(path, [raw])
            index, loaded = next(iter_npz_rows(path))
            self.assertEqual(index, 0)
            self.assertEqual(decode_row(loaded).board, decode_row(raw).board)
            for replacement, code in (
                (npy((1, 64), "|O", bytes(512)), "npy_dtype_order"),
                (npy((1, 64), "<f4", bytes(256), order=True), "npy_dtype_order"),
                (npy((1, 63), "<f4", bytes(252)), "npy_shape"),
                (npy((1, 64), "<f4", bytes(252)), "npy_payload_size"),
                (npy((2, 64), "<f4", bytes(512)), "npz_rows"),
            ):
                write_npz(path, [raw], overrides={"globalInputNC": replacement})
                with self.subTest(code=code), self.assertRaisesRegex(DataFormatError, code):
                    list(iter_npz_rows(path))

    def test_audit_filters_stage_reports_invalid_and_groups_across_files(self):
        config = {"schema_version": 1, "max_rows_per_file": 100, "examples_per_profile": 1,
                  "exclude_hit_turn_limit": True,
                  "require_standard_inventory": True, "require_main_game": True,
                  "profiles": [{"name": "candidate", "scoring": 0, "draw": "draw", "loop": "seventhree"}]}
        first = raw_row()
        globals_ = list(first.globals)
        globals_[0] = 1
        mid = replace(raw_row({38: [(1, 7)]}), globals=tuple(globals_))
        targets = list(first.targets)
        targets[41] = 7  # distinct game, same board family
        second = replace(first, targets=tuple(targets))
        side_targets = list(first.targets)
        side_targets[33] = 0
        side = replace(first, targets=tuple(side_targets))
        invalid = raw_row({1: [(1, 7)]})
        with tempfile.TemporaryDirectory() as temporary:
            paths = [Path(temporary) / name for name in ("a.npz", "b.npz")]
            write_npz(paths[0], [first, mid, invalid, raw_row({6: [(1, 7), (2, 7)]})])
            write_npz(paths[1], [second, side])
            report, examples = audit_dataset(paths, config)
        self.assertEqual((report["checked_rows"], report["invalid_rows"]), (6, 1))
        self.assertEqual(report["invalid_reasons"], {"piece_overlap": 1})
        self.assertEqual(report["stages"], {"0": 4, "1": 1})
        self.assertEqual(report["profile_exclusions"]["candidate"],
                         {"nonstandard_inventory": 1, "side_search_target": 1})
        stats = report["profiles"]["candidate"]
        self.assertEqual(stats["rows"], 2)
        self.assertEqual([f["profile_rows"] for f in report["files"]], [{"candidate": 1}, {"candidate": 1}])
        self.assertEqual(stats["grouping"]["unique_games"], 2)
        self.assertEqual(stats["grouping"]["connected_components"], 1)
        self.assertEqual(len(examples), 3)
        json.dumps(report)


if __name__ == "__main__":
    unittest.main()
