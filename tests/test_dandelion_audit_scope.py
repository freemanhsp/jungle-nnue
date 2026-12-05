"""Audit scope must never turn an interrupted game into a win/draw/loss."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    'dandelion_audit', Path(__file__).resolve().parents[1] / 'scripts/verify_dandelion_matches.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class AuditScopeTests(unittest.TestCase):
    def setUp(self):
        self.inventory = audit.expected_inventory()
        self.games = [{**r, 'complete': True, 'result': {'winner': 1, 'reason': 'den'}}
                      for r in self.inventory]

    def report(self, games, complete=False):
        return {'games': games, 'complete': complete, 'expected_games': 48}

    def test_full_schedule_and_explicit_budget_stop(self):
        self.assertEqual(len(audit.result_scope(self.report(self.games, True), self.inventory, False)), 48)
        rows = self.games[:37]
        rows[-1] = {**rows[-1], 'complete': False, 'result': None}
        with self.assertRaisesRegex(ValueError, 'explicit'):
            audit.result_scope(self.report(rows), self.inventory, False)
        self.assertEqual(len(audit.result_scope(self.report(rows), self.inventory, True)), 37)

    def test_gap_and_out_of_order_games_rejected(self):
        for rows in (self.games[1:], [self.games[1], self.games[0]]):
            with self.assertRaisesRegex(ValueError, 'prefix'):
                audit.result_scope(self.report(rows), self.inventory, True)

    def test_unfinished_result_and_false_full_claim_rejected(self):
        rows = [{**self.games[0], 'complete': False, 'result': {'winner': 0, 'reason': 'no_capture'}}]
        with self.assertRaisesRegex(ValueError, 'unfinished'):
            audit.result_scope(self.report(rows), self.inventory, True)
        with self.assertRaisesRegex(ValueError, 'completeness'):
            audit.result_scope(self.report(self.games[:36], True), self.inventory, True)

    def test_unfinished_game_excluded_from_wdl_denominator(self):
        rows = [{'student_result': 'draw', 'result': {'winner': 0, 'reason': 'no_capture'}},
                {'student_result': 'unfinished', 'result': None}]
        result = audit.wdl(rows)
        self.assertEqual((result['games'], result['draws'], result['score_fraction']), (1, 1, .5))

    def test_pending_request_must_bind_exact_unanswered_teacher_history(self):
        assignment = self.inventory[0]
        initial = audit.initial_position().to_dict()
        move = list(audit.independent_moves(initial)[0])
        final = audit.independent_play(initial, move)
        identifier = assignment['id'] + '-ply1'
        record = {'stop_reason': 'teacher_deadline', 'unanswered_request': identifier,
                  'log': {'initial': initial, 'moves': [{'move': move}], 'final': final}}
        request = {'id': identifier, 'initial': initial, 'moves': [move], 'mode': 'recommend', 'visits': 64}
        pending = {identifier: audit.canonical(request)}
        self.assertEqual(audit.unanswered_budget_request(record, assignment, {}, pending), request)
        for answers, requests in (({identifier: 'already_answered'}, pending), ({}, {}),
                                  ({}, {identifier: audit.canonical({**request, 'moves': []})})):
            with self.assertRaisesRegex(ValueError, 'history/side'):
                audit.unanswered_budget_request(record, assignment, answers, requests)


if __name__ == '__main__':
    unittest.main()
