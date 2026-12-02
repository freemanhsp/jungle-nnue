"""Independent occupied-geometry, static-ID and perspective risks."""

import unittest

from jungle_nnue.captures import can_capture
from jungle_nnue.pikafish_transfer.features import (DEFAULT_SPEC, board_indices, extract,
                                                   opposite_board, reflect_board)
from jungle_nnue.pikafish_transfer.geometry import (allowed_square, friendly_occupied_geometry,
                                                   relation_key, relationship_edges)
from jungle_nnue.pikafish_transfer.vocabulary import vocabulary


def observation(pieces, context=None):
    board = [0] * 63
    for square, piece in pieces.items():
        board[square] = piece
    return {"schema": "jungle-observation-wld-v1", "board": board,
            "history": [[] for _ in range(14)],
            "rules": {"scoring": 0, "draw": "draw", "loop": "none"},
            "common_globals": [0.] * 17 if context is None else context}


class TransferFeatureTests(unittest.TestCase):
    def test_friendly_geometry_is_not_same_piece_capture(self):
        record = observation({14: 2, 15: 8, 16: -1})
        board = record["board"]
        self.assertTrue(friendly_occupied_geometry(board, 14, 15))
        hypothetical = board.copy(); hypothetical[15] = -8
        self.assertFalse(can_capture(hypothetical, 14, 15))
        after = board.copy(); after[15] = -1; after[16] = 0
        self.assertTrue(can_capture(after, 14, 15))
        edges = relationship_edges(board)
        self.assertIn(relation_key(2, 14, 8, 15), edges)
        self.assertIn(relation_key(-1, 16, 8, 15), edges)
        self.assertNotIn(relation_key(2, 14, 8, 15), relationship_edges(board, "enemy"))

    def test_water_traps_and_remote_jump_blockers(self):
        water = observation({22: 1, 15: 2})["board"]
        self.assertFalse(friendly_occupied_geometry(water, 22, 15))
        self.assertFalse(friendly_occupied_geometry(water, 15, 22))
        river_enemy = observation({22: 1, 23: -1})["board"]
        self.assertEqual(set(relationship_edges(river_enemy)),
                         {relation_key(1, 22, -1, 23), relation_key(-1, 23, 1, 22)})
        trap = observation({57: 8, 58: -1})["board"]
        self.assertIn(relation_key(8, 57, -1, 58), relationship_edges(trap))
        # Moving from an enemy trap does not independently reduce attack rank.
        from_trap = observation({10: 8, 11: -7})["board"]
        self.assertIn(relation_key(8, 10, -7, 11), relationship_edges(from_trap))
        jump = observation({21: 6, 24: 5})["board"]
        self.assertTrue(friendly_occupied_geometry(jump, 21, 24))
        for blocker in (1, -1):
            blocked = jump.copy(); blocked[22] = blocker
            self.assertFalse(friendly_occupied_geometry(blocked, 21, 24))
        enemy = observation({21: 6, 24: -5})["board"]
        self.assertIn(relation_key(6, 21, -5, 24), relationship_edges(enemy))
        enemy[23] = 1
        self.assertNotIn(relation_key(6, 21, -5, 24), relationship_edges(enemy))

    def test_static_vocabulary_legality_identity_and_bounds(self):
        table = vocabulary("both")
        self.assertGreater(table.enemy_count, 0); self.assertGreater(table.friendly_count, 0)
        self.assertEqual(table.enemy_count + table.friendly_count, len(table.keys))
        self.assertEqual(table.keys, tuple(sorted(set(table.keys))))
        self.assertEqual(len(table.sha256), 64)
        for i, key in enumerate(table.keys):
            side, rank, source, other_side, other_rank, target = key
            pc = rank if side == 0 else -rank
            other = other_rank if other_side == 0 else -other_rank
            self.assertNotEqual(pc, other)
            self.assertTrue(allowed_square(pc, source))
            self.assertTrue(allowed_square(other, target))
            self.assertEqual(table.index(key), i)
        with self.assertRaises(ValueError):
            table.index((0, 1, 0, 1, 8, 62))
        self.assertEqual(vocabulary("none").keys, ())
        self.assertEqual(vocabulary("enemy").friendly_count, 0)
        for pieces in ({14: 2, 15: 8, 16: -1}, {21: 6, 24: -5}, {22: 1, 23: -1}):
            record = observation(pieces)
            result = extract(record)
            for view in result.views:
                self.assertEqual(len(view), len(set(view)))
                self.assertTrue(all(0 <= i < 1008 + len(table.keys) for i in view))

    def test_full_board_mirror_dual_view_and_input_rejection(self):
        record = observation({14: 2, 15: 8, 20: -3}, list(range(17)))
        result = extract(record)
        mirrored = dict(record, board=list(reflect_board(record["board"])))
        self.assertEqual(result.views, extract(mirrored).views)
        self.assertEqual(result.context, tuple(float(i) for i in range(17)))
        other = dict(record, board=list(opposite_board(record["board"])))
        self.assertEqual(result.views[::-1], extract(other).views)
        raw = {**DEFAULT_SPEC, "mirror": False, "relations": "none"}
        ids, flag = board_indices(observation({0: 1})["board"], raw)
        self.assertEqual(ids, (0,)); self.assertFalse(flag)
        with self.assertRaises(ValueError): extract(observation({59: 1}))
        with self.assertRaises(ValueError): extract(observation({22: 2}))
        with self.assertRaises(ValueError): extract(observation({0: 1, 1: 1}))
        with self.assertRaises(ValueError): extract(observation({0: 1}, [float("nan")] * 17))


if __name__ == "__main__":
    unittest.main()
