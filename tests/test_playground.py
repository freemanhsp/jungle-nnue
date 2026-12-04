"""Human-play boundaries; synthetic evaluator, no real models or native teacher."""
import json
from pathlib import Path
import tempfile
import unittest

from jungle_nnue.data.development import sha256_file
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import initial_position, legal_moves
from jungle_nnue.playground import Conflict, Playground

MODEL = 'P-H128-R10-seed1729'


class Dummy:
    def __call__(self, position):
        return .2

    def probabilities(self, position):
        return .6, .1, .3


class PlaygroundTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(); self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.service = Playground(self.root, loader=lambda name: Dummy())

    def new(self, **kwargs):
        return self.service.new({'model': MODEL, 'human_side': 1, 'depth': 2, **kwargs})

    def test_illegal_and_duplicate_moves_cannot_advance_the_game(self):
        state = self.new(); payload = {'id': state['id'], 'revision': 0}
        with self.assertRaises(ValueError):
            self.service.move({**payload, 'move': [0, 62]})
        self.assertEqual(self.service.sessions[state['id']].game.position.ply, 0)
        legal = state['legal_moves'][0]
        moved = self.service.move({**payload, 'move': legal})
        self.assertEqual(moved['position']['ply'], 1)
        self.assertEqual(moved['human_wld'], [.1, .6, .3])
        with self.assertRaises(Conflict):
            self.service.move({**payload, 'move': legal})
        with self.assertRaisesRegex(ValueError, '不是你的回合'):
            self.service.move({'id': state['id'], 'revision': 1, 'move': moved['legal_moves'][0]})

    def test_ai_and_undo_restore_exact_position_and_export_history(self):
        initial = self.new(); key = initial['id']
        moved = self.service.move({'id': key, 'revision': 0, 'move': initial['legal_moves'][0]})
        reply = self.service.ai({'id': key, 'revision': moved['revision']})
        self.assertEqual(reply['position']['ply'], 2)
        self.assertFalse(reply['needs_ai'])
        self.assertEqual(reply['last_search']['completed_depth'], 2)
        restored = self.service.undo({'id': key, 'revision': reply['revision']})
        self.assertEqual(restored['position'], initial['position'])
        self.assertEqual(restored['history'], [])
        archive = json.loads((self.root / 'artifacts/runs/playground' / (key + '.json')).read_text())
        self.assertEqual(Game.replay(archive['log']).position.to_dict(), initial['position'])
        self.assertFalse(archive['formal_experiment'])

    def test_replay_branch_preserves_history_and_blocks_crossing_branch_boundary(self):
        game = Game(initial_position())
        for _ in range(4):
            game.push(legal_moves(game.position)[0])
        path = self.root / 'artifacts/runs/dandelion-matches/v1'; path.mkdir(parents=True)
        saved = path / 'game.json'
        saved.write_text(json.dumps({'log': game.to_dict(), 'result': {'winner': 1, 'reason': 'teacher_resignation'},
            'black': MODEL, 'white': 'Dandelion'}))
        row = {'id': 'saved', 'path': saved.relative_to(self.root).as_posix(), 'sha256': sha256_file(saved),
            'condition': 'P-H128-R10', 'seed': 1729, 'swap': 0, 'opening_index': 0,
            'complete': True, 'result': {'winner': 1, 'reason': 'teacher_resignation'}, 'turns': 0, 'student': MODEL}
        (path / 'partial.json').write_text(json.dumps({'games': [row]}))
        state = self.new(replay_id='saved', replay_index=3)
        self.assertEqual(state['human_side'], -1)
        self.assertEqual(state['position'], game.positions[3].to_dict())
        self.assertEqual(len(state['history']), 3)
        with self.assertRaisesRegex(ValueError, '开局位置'):
            self.service.undo({'id': state['id'], 'revision': 0})
        saved.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.service.replay('saved')

    def test_ai_first_and_invalid_settings(self):
        state = self.new(human_side=-1)
        self.assertTrue(state['needs_ai'])
        self.assertEqual(state['human_wld'], [.1, .6, .3])
        moved = self.service.ai({'id': state['id'], 'revision': 0})
        self.assertEqual(moved['position']['ply'], 1)
        self.assertFalse(moved['can_undo'])
        with self.assertRaises(ValueError):
            self.service.undo({'id': state['id'], 'revision': moved['revision']})
        for changes in ({'depth': 64}, {'human_side': True}, {'model': '../../weights'}):
            with self.assertRaises(ValueError):
                self.new(**changes)


if __name__ == '__main__':
    unittest.main()
