"""Distinct risks: exact candidate values, interruption, provenance and audit rejection."""

import copy
import math
import unittest

from jungle_nnue.engine.decision_diagnostic import NodeBudget, mirror_history, rank_moves, selected_turns
from jungle_nnue.engine.decision_verification import check_table
from jungle_nnue.engine.evaluation import handcrafted
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import Move, Position
from jungle_nnue.engine.verification import exhaustive, independent_play, replay


def position(pieces, **kwargs):
    board = [0] * 63
    for square, piece in pieces.items():
        board[square] = piece
    return Position(tuple(board), **kwargs)


class DecisionDiagnosticTests(unittest.TestCase):
    def test_each_root_candidate_is_exact_not_a_pruning_bound(self):
        for p in (position({17: 2, 62: -8}), position({45: 3, 61: 8, 53: -2})):
            for depth in (1, 2, 3, 4):
                table = rank_moves(p, handcrafted, depth)
                self.assertTrue(table['complete'])
                for row in table['rows']:
                    child = independent_play(p.to_dict(), row['move'])
                    value = -exhaustive(child, depth - 1, handcrafted, distance=1)[0]
                    self.assertAlmostEqual(row['value'], value, places=12)
                audit = check_table({'kind': 'fixture', 'position': p.to_dict()},
                                    {'evaluator': 'handcrafted', **table}, handcrafted)
                self.assertEqual(audit['max_score_error'], 0.)

    def test_interrupted_tables_hide_partial_rankings_and_share_node_budget(self):
        p = position({17: 2, 62: -8})
        budget = NodeBudget(30, math.inf)
        first = rank_moves(p, handcrafted, 1, budget=budget)
        second = rank_moves(p, handcrafted, 3, budget=budget)
        self.assertTrue(first['complete'])
        self.assertFalse(second['complete'])
        self.assertEqual(second['stop_reason'], 'total_node_budget')
        self.assertEqual(first['nodes'] + second['nodes'], 30)
        self.assertEqual(second['rows'], [])
        self.assertIsNone(second['chosen'])
        local = rank_moves(p, handcrafted, 2, max_nodes=4)
        self.assertFalse(local['complete'])
        self.assertEqual(local['stop_reason'], 'table_node_budget')
        self.assertEqual(local['best_moves'], [])

    def test_metadata_selection_and_mirrored_capture_history_preserve_counters(self):
        turns = [{'evaluator': 'f1-h64-soft' if i % 2 == 0 else 'handcrafted',
                  'search': {'completed_depth': 1 if i == 2 else 2}} for i in range(14)]
        self.assertEqual(selected_turns(turns), [(2, ['early']), (6, ['middle']), (8, ['late'])])
        self.assertEqual(selected_turns(turns[:2]), [(0, ['early', 'middle', 'late'])])
        game = Game(position({51: 8, 52: -1, 0: -3}, ply=20, no_capture=7))
        for move in (Move(51, 52), Move(0, 1), Move(52, 45)):
            game.push(move)
        mirrored = mirror_history(game.to_dict())
        expected_board = [v for y in range(9) for v in game.position.board[y * 7:(y + 1) * 7][::-1]]
        self.assertEqual(replay(mirrored)[-1]['board'], expected_board)
        self.assertEqual(mirrored['final']['ply'], 23)
        self.assertEqual(mirrored['final']['no_capture'], 2)
        self.assertEqual(mirror_history(mirrored), game.to_dict())

    def test_independent_audit_rejects_omitted_moves_and_false_terminal_claims(self):
        p = position({45: 3, 61: 8, 53: -2})
        case = {'kind': 'fixture', 'position': p.to_dict()}
        table = {'evaluator': 'terminal-only', **rank_moves(p, lambda p: 0., 4)}
        audit = check_table(case, table, lambda p: 0.)
        self.assertEqual(audit['oracle_moves'], len(table['rows']))
        self.assertEqual(set(map(tuple, table['best_moves'])), {(45, 52), (61, 60)})
        missing = copy.deepcopy(table)
        missing['rows'].pop()
        with self.assertRaisesRegex(ValueError, 'omits or duplicates'):
            check_table(case, missing, lambda p: 0.)
        false = copy.deepcopy(table)
        false['rows'][0]['value'] = .5
        with self.assertRaises(ValueError):
            check_table(case, false, lambda p: 0.)


if __name__ == '__main__':
    unittest.main()
