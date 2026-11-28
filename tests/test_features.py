"""Hand-specified feature semantics, without training dependencies."""

import copy
import unittest

from jungle_nnue.features import extract_features


def observation():
    return {"schema": "jungle-observation-wld-v1", "board": [0] * 63,
            "common_globals": [0.0] * 17, "history": [[] for _ in range(14)],
            "rules": {"scoring": 0, "draw": "draw", "loop": "none"}}


class FeatureTests(unittest.TestCase):
    def test_hand_indices_and_label_isolation(self):
        row = observation()
        row["board"][0] = 1  # Current rat, square 0: genuine feature ID 0.
        row["board"][62] = -8  # Opponent elephant: final feature ID.
        row["common_globals"][16] = 0.75
        expected = extract_features(row)
        self.assertEqual(expected.piece_ids, (0, 1007))
        self.assertEqual(expected.common_globals[-1], 0.75)
        row.update(target_wld=[1, 0, 0], weight=0.2, source={"visits": 999}, group_id="unused")
        self.assertEqual(extract_features(row), expected)
        self.assertEqual(extract_features(observation()).piece_ids, ())

    def test_reject_incompatible_semantics(self):
        invalid = []
        row = observation()
        row["board"][0:2] = [1, 1]
        invalid.append(row)
        row = observation()
        row["history"][0] = [3]
        invalid.append(row)
        row = observation()
        row["rules"]["loop"] = "seventhree"
        invalid.append(row)
        row = observation()
        row["common_globals"][0] = float("nan")
        invalid.append(row)
        for row in invalid:
            with self.subTest(row=row), self.assertRaises(ValueError):
                extract_features(copy.deepcopy(row))


if __name__ == "__main__":
    unittest.main()
