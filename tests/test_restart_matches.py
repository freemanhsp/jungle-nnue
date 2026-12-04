"""Opening isolation, color scoring, and saved-prefix continuation risks."""
import copy
import unittest

from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import legal_moves
from jungle_nnue.engine.verification import replay
from jungle_nnue.restart_matches import make_openings, inventory, summarize, _family, _merge, PAIRS


class RestartMatchTests(unittest.TestCase):
    def test_opening_collision_skips_seed_and_preserves_color_pairs(self):
        cfg = {'opening_seed': 73140500, 'opening_count': 8, 'opening_plies': 16, 'pairs': PAIRS}
        first = make_openings(cfg)
        forbidden = {_family(Game.replay(first['games'][0]['log']).position)}
        revised = make_openings(cfg, forbidden)
        self.assertIn(73140500, revised['rejected_seeds'])
        self.assertEqual(revised, make_openings(cfg, forbidden))
        assignments = inventory(cfg)
        self.assertEqual(len({a['id'] for a in assignments}), 80)
        for a, b in zip(assignments[::2], assignments[1::2]):
            self.assertEqual((a['black'], a['white']), (b['white'], b['black']))

    def test_resume_merge_keeps_original_opening_and_all_turns(self):
        cfg = {'opening_seed': 73140500, 'opening_count': 1, 'opening_plies': 16}
        opening = make_openings(cfg)['games'][0]['log']
        game = Game.replay(opening)
        game.push(legal_moves(game.position)[0]); previous = {'turns': [{'saved': 1}], 'log': game.to_dict()}
        game.push(legal_moves(game.position)[0])
        current = {'turns': [{'new': 2}], 'log': game.to_dict()}
        merged = _merge(current, previous, opening)
        self.assertEqual(merged['turns'], [{'saved': 1}, {'new': 2}])
        self.assertEqual(merged['opening_plies'], 16)
        self.assertEqual(len(replay(merged['log'])), 19)
        self.assertEqual(merged['log']['moves'][:16], opening['moves'])

    def test_summary_uses_player_identity_under_color_swap(self):
        base = {'pair': ['R10', 'N'], 'complete': True, 'black': 'N', 'white': 'R10',
                'result': {'winner': -1, 'reason': 'den'}, 'turns': 20}
        loss = copy.deepcopy(base); loss['result']['winner'] = 1
        draw = copy.deepcopy(base); draw['result'] = {'winner': 0, 'reason': 'limit'}
        score = summarize([base, loss, draw], [['R10', 'N']])['R10 / N']
        self.assertEqual((score['wins'], score['draws'], score['losses']), (1, 1, 1))
        self.assertEqual(score['score_fraction'], .5)


if __name__ == '__main__':
    unittest.main()
