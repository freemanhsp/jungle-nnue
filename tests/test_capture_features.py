"""Hand-confirmed capture rules and F2 victim indexing."""

import unittest

from jungle_nnue.captures import potential_captures
from jungle_nnue.features import F2_FEATURE_SCHEMA, extract_features
from test_features import observation


def position(pieces):
    row = observation()
    for x, y, piece in pieces:
        row["board"][y * 7 + x] = piece
    return row


class CaptureTests(unittest.TestCase):
    def test_land_ranks_rat_elephant_and_target_trap_priority(self):
        cases = [
            ([(0, 1, 1), (1, 1, -8)], ((7, 8),)),
            ([(0, 1, 2), (1, 1, -2)], ((7, 8), (8, 7))),
            ([(2, 7, 8), (2, 8, -1)], ((51, 58), (58, 51))),
            ([(2, 1, 8), (2, 0, -1)], ((2, 9),)),
            ([(3, 1, 3), (3, 2, -2)], ((10, 17), (17, 10))),
            ([(3, 7, 1), (3, 8, -8)], ()),
            ([(0, 1, 3), (1, 2, -2)], ()),
            ([(6, 1, 3), (0, 2, -2)], ()),
        ]
        for pieces, expected in cases:
            with self.subTest(pieces=pieces):
                self.assertEqual(potential_captures(position(pieces)["board"]), expected)

    def test_river_banks_and_jump_blocking(self):
        cases = [
            ([(0, 3, 1), (1, 3, -1)], ()),
            ([(1, 3, 1), (2, 3, -1)], ((22, 23), (23, 22))),
            ([(1, 3, 1), (0, 3, -8)], ()),
            ([(0, 4, 6), (3, 4, -3)], ((28, 31),)),
            ([(0, 4, 6), (3, 4, -3), (1, 4, 1)], ()),
            ([(0, 4, 6), (3, 4, -3), (1, 4, -1)], ()),
            ([(2, 2, 7), (2, 6, -6)], ((16, 44),)),
            ([(2, 2, 7), (2, 6, -6), (2, 4, 1)], ()),
        ]
        for pieces, expected in cases:
            with self.subTest(pieces=pieces):
                self.assertEqual(potential_captures(position(pieces)["board"]), expected)

    def test_victim_flags_are_unique_and_source_fields_do_not_enter_features(self):
        row = position([(0, 1, 3), (1, 0, 4), (1, 1, -2)])
        self.assertEqual(potential_captures(row["board"]), ((1, 8), (7, 8)))
        base = extract_features(row)
        feature = extract_features(row, F2_FEATURE_SCHEMA)
        self.assertEqual(feature.piece_ids, base.piece_ids)
        self.assertEqual(feature.common_globals, base.common_globals)
        self.assertEqual(feature.threat_ids, (1583,))
        row.update(target_wld=[0, 1, 0], source={"visits": 123}, weight=0.1)
        self.assertEqual(extract_features(row, F2_FEATURE_SCHEMA), feature)

    def test_reflection_and_side_orientation_preserve_capture_pairs(self):
        row = position([(0, 4, 6), (3, 4, -3), (3, 1, 8), (2, 1, -1)])
        original = potential_captures(row["board"])
        for mapping, multiplier in ((lambda s: s // 7 * 7 + 6 - s % 7, 1),
                                    (lambda s: (8 - s // 7) * 7 + s % 7, -1)):
            transformed = [0] * 63
            for square, piece in enumerate(row["board"]):
                transformed[mapping(square)] = multiplier * piece
            expected = tuple(sorted((mapping(a), mapping(b)) for a, b in original))
            self.assertEqual(potential_captures(transformed), expected)


if __name__ == "__main__":
    unittest.main()
