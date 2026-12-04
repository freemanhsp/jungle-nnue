"""Mixed-player risks: history, resignation, strict depth and crash recovery."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.dandelion_matches import (inventory, request_for, result_for, summary,
    audit_game, cached_answer, recover_responses)
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import initial_position, legal_moves


class DandelionMatchTests(unittest.TestCase):
    def test_balanced_frozen_inventory_and_color_aware_results(self):
        cfg = {'conditions': ['P', 'F1'], 'seeds': [1729, 1730, 1731], 'opening_count': 4}
        rows = inventory(cfg)
        self.assertEqual(len(rows), 48)
        self.assertEqual(len({r['id'] for r in rows}), 48)
        first, second = rows[:2]
        self.assertEqual((first['black'], first['white']), (second['white'], second['black']))
        games = [{**first, 'complete': True, 'result': {'winner': 1, 'reason': 'den_entry'}},
                 {**second, 'complete': True, 'result': {'winner': 1, 'reason': 'teacher_resignation'}}]
        got = summary(games)['P']
        self.assertEqual((got['wins'], got['draws'], got['losses']), (1, 0, 1))
        games.append({**first, 'complete': False, 'result': None})
        self.assertEqual(summary(games)['P']['games'], 2)

    def test_complete_history_and_resignation_do_not_fabricate_a_move(self):
        game = Game(initial_position())
        for _ in range(7):
            game.push(legal_moves(game.position)[0])
        log = game.to_dict(); original = copy.deepcopy(log)
        req = request_for(log, 'game-ply7', 64)
        self.assertEqual(req['initial'], initial_position().to_dict())
        self.assertEqual(req['moves'], [m.to_list() for m in game.moves])
        self.assertEqual((req['mode'], req['visits']), ('recommend', 64))
        self.assertEqual(result_for(log, {'side': -1})['winner'], 1)
        self.assertEqual(log, original)
        with self.assertRaisesRegex(ValueError, 'current turn'):
            result_for(log, {'side': 1})

    def test_cached_answer_rejects_same_id_with_different_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); (base / 'responses').mkdir()
            req = request_for(Game(initial_position()).to_dict(), 'one', 64)
            path = base / 'responses/one.json'
            path.write_text(json.dumps({'request': req, 'response': {}, 'wall_seconds': 1}))
            with patch('jungle_nnue.dandelion_matches.audit_teacher') as audit:
                self.assertIsNotNone(cached_answer(base, req)); audit.assert_called_once()
            changed = copy.deepcopy(req); changed['moves'] = [[0, 7]]
            with self.assertRaisesRegex(ValueError, 'complete history'):
                cached_answer(base, changed)

    def test_transport_answer_recovered_without_a_second_native_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); (base / 'responses').mkdir()
            folder = base / 'transport/session-1'; folder.mkdir(parents=True)
            req = request_for(Game(initial_position()).to_dict(), 'one', 64)
            response = {'id': 'one', 'status': 'ok'}
            (folder / 'requests.jsonl').write_text(json.dumps(req) + '\n')
            (folder / 'responses.jsonl').write_text(json.dumps(response) + '\n' + '{"id":')
            with patch('jungle_nnue.dandelion_matches.audit_teacher') as audit:
                recover_responses(base); recover_responses(base)
                audit.assert_called_once()
            got = json.loads((base / 'responses/one.json').read_text())
            self.assertEqual(got['response'], response)
            self.assertIsNone(got['wall_seconds'])

    def test_unfinished_student_iteration_cannot_be_played(self):
        game = Game(initial_position()); opening = game.to_dict()
        game.push(legal_moves(game.position)[0])
        assignment = {'id': 'one', 'black': 'student', 'white': 'Dandelion'}
        record = {**assignment, 'log': game.to_dict(), 'resignation': None, 'complete': False,
                  'result': None, 'turns': [{'search': {'completed_depth': 1, 'value': 0.,
                      'move': game.moves[0].to_list(), 'stop_reason': 'node_limit'}}]}
        with self.assertRaisesRegex(ValueError, 'incomplete student depth'):
            audit_game(Path('.'), record, opening, assignment, {'search': {'max_depth': 2}}, {})


if __name__ == '__main__':
    unittest.main()
