"""Independent rule examples and state/replay boundary risks."""

import copy
import math
import unittest

from jungle_nnue.engine.context import common_globals, observation
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import Move, Position, Rules, adjudicate, initial_position, legal_moves, play


def position(pieces, side=1, ply=0, no_capture=0, rules=Rules()):
    board = [0] * 63
    for square, piece in pieces.items():
        board[square] = piece
    return Position(tuple(board), side, ply, no_capture, rules)


class RulesTests(unittest.TestCase):
    def test_initial_inventory_and_exact_first_moves(self):
        p = initial_position()
        self.assertEqual(p.board[62], 7)
        self.assertEqual(p.board[56], 6)
        self.assertEqual(p.board[42], 8)
        self.assertEqual(p.board[48], 1)
        self.assertEqual(len(legal_moves(p)), 24)
        self.assertIn(Move(48, 41), legal_moves(p))
        self.assertNotIn(Move(56, 59), legal_moves(p))

    def test_water_capture_and_trap_precedence(self):
        p = position({15: 1, 22: -1, 6: -7})
        self.assertNotIn(Move(15, 22), legal_moves(p))
        p = position({22: 1, 15: -1, 6: -7})
        self.assertNotIn(Move(22, 15), legal_moves(p))
        self.assertIn(Move(22, 21), legal_moves(p))
        p = position({51: 8, 52: -1})
        self.assertIn(Move(51, 52), legal_moves(p))
        p = position({8: 8, 9: -1})
        self.assertNotIn(Move(8, 9), legal_moves(p))
        p = position({10: 1, 17: -8})  # Attacker in enemy trap retains rank exceptions.
        self.assertIn(Move(10, 17), legal_moves(p))

    def test_jumps_blocked_by_either_rat_and_white_direction(self):
        p = position({21: 6, 24: -2})
        self.assertIn(Move(21, 24), legal_moves(p))
        for rat in (1, -1):
            p = position({21: 6, 24: -2, 22: rat})
            self.assertNotIn(Move(21, 24), legal_moves(p))
        p = position({15: -7, 43: 2}, side=-1)
        self.assertIn(Move(15, 43), legal_moves(p))

    def test_counter_terminal_precedence_and_no_move(self):
        p = position({10: 1, 6: -7}, ply=1, no_capture=1, rules=Rules(2, 2))
        end = play(p, Move(10, 3))
        self.assertEqual(adjudicate(end).to_dict(), {"winner": 1, "reason": "den"})
        with self.assertRaises(ValueError):
            play(end, Move(6, 13))
        p = position({8: 1, 9: -8}, ply=1, rules=Rules(2, 0))
        self.assertEqual(adjudicate(play(p, Move(8, 9))).reason, "max_plies")
        p = position({8: 1, 9: -8})
        self.assertEqual(adjudicate(play(p, Move(8, 9))).to_dict(), {"winner": 1, "reason": "no_moves"})
        p = position({0: 2, 1: -8, 7: -7})
        self.assertEqual(adjudicate(p).winner, -1)

    def test_undo_strict_replay_and_repeat_has_no_special_result(self):
        game = Game(position({0: 2, 62: -2}, rules=Rules(0, 0)))
        original = game.position
        for _ in range(3):
            for move in (Move(0, 1), Move(62, 61), Move(1, 0), Move(61, 62)):
                game.push(move)
        self.assertIsNone(adjudicate(game.position))
        self.assertEqual(game.position.no_capture, 12)
        record = game.to_dict()
        self.assertEqual(Game.replay(record).position, game.position)
        bad = copy.deepcopy(record)
        bad['moves'][0]['position_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            Game.replay(bad)
        for _ in range(12):
            game.pop()
        self.assertIs(game.position, original)
        with self.assertRaises(ValueError):
            Position.from_dict({**original.to_dict(), 'side': True})
        game = Game(position({8: 1, 9: -8}, ply=7, no_capture=5))
        original = game.position
        game.push(Move(8, 9))
        self.assertEqual(game.position.no_capture, 0)
        bad = game.to_dict()
        bad['result'] = {'winner': -1, 'reason': 'no_moves'}
        with self.assertRaises(ValueError):
            Game.replay(bad)
        self.assertIs(game.pop(), original)

    def test_reject_invalid_complete_state(self):
        for pieces in ({22: 2}, {0: 1, 7: 1}, {59: 1}, {3: -1}):
            with self.assertRaises(ValueError):
                position(pieces)
        with self.assertRaises(ValueError):
            position({0: 1}, ply=1, no_capture=2)
        with self.assertRaises(ValueError):
            Rules.from_dict({'schema': 'another-rule', 'max_plies': 400, 'max_no_capture': 200})

    def test_context_float32_parity_and_white_y_flip(self):
        p = position({14: -1, 48: 8}, side=-1, ply=399, no_capture=198)
        context = common_globals(p)
        self.assertEqual(len(context), 17)
        self.assertEqual(context[6], 1.)
        self.assertEqual(context[13], -1.)
        self.assertAlmostEqual(context[1], math.exp(-1 / 150), places=7)
        record = observation(p)
        self.assertEqual(record['board'][42], 1)
        self.assertEqual(record['board'][20], -8)
        self.assertEqual(common_globals(position({0: 1, 62: -1}, rules=Rules(0, 0))), [0.] * 17)


if __name__ == '__main__':
    unittest.main()
