"""Transfer-only risks: old structural protection, namespace, and inventory."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from jungle_nnue.data.transfer_dataset import (episode_namespace, namespace_games,
                                               protected_families, same_inventory)
from jungle_nnue.data.standard_dataset import family, split_plan
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import initial_position, legal_moves


class TransferDatasetTests(unittest.TestCase):
    def trajectory(self):
        game = Game(initial_position())
        for _ in range(17):
            game.push(legal_moves(game.position)[0])
        return game

    def test_old_standard_confirmation_structure_protects_new_whole_episode(self):
        game = self.trajectory()
        position = game.position.to_dict()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with gzip.open(root / 'graph.json.gz', 'wt') as stream:
                json.dump({'edges': []}, stream)
            (root / 'pilot.json').write_text(json.dumps({'candidates': []}))
            (root / 'old.json').write_text(json.dumps({
                'games': [{'id': 'old-confirmation', 'role': 'confirmation', 'log': game.to_dict()}],
                'candidates': [{'id': 'old-unscored-child', 'position': position}]}))
            cfg = {'inputs': {key: {'path': value} for key, value in (
                ('historical_graph', 'graph.json.gz'), ('pilot_package', 'pilot.json'),
                ('old_standard_package', 'old.json'))}, 'generation': {'public_prefix_plies': 16}}
            protected = protected_families(root, cfg)
            self.assertIn(family(game.position), protected)
            self.assertIn(family(initial_position()), protected)
            plan = split_plan([{'id': 'mt1-p0-g0', 'role': 'train', 'log': game.to_dict()}], [], protected)
            self.assertEqual(plan['assignments'], {})
            self.assertEqual(plan['quarantined'], {'mt1-p0-g0': 'historical_family'})
            self.assertTrue(all(v == 0 for v in plan['overlap_families'].values()))

    def test_namespace_retains_seed_profile_and_rejects_reapplication(self):
        profiles = [['random', 'hand']] * 8
        recipe = {'namespace': 'mt1-', 'seed': 1729, 'profiles': profiles}
        games = [{'id': f'p{pi}-g{i}', 'seed': 1729 + pi * 100 + i, 'profile': profile}
                 for pi, profile in enumerate(profiles) for i in range(6)]
        result = namespace_games(games, recipe)
        self.assertEqual(len({e['id'] for e in result}), 48)
        self.assertEqual(result[0]['id'], 'mt1-p0-g0')
        self.assertEqual(result[-1]['id'], 'mt1-p7-g5')
        with self.assertRaises(ValueError):
            namespace_games(result, recipe)
        self.assertEqual(episode_namespace({'id_prefix': 'mt-'}), 'mt-')
        with self.assertRaises(ValueError):
            episode_namespace({'namespace': 'a-', 'id_prefix': 'b-'})

    def test_inventory_flag_uses_owned_piece_multiset_and_ignores_square(self):
        package = {'candidates': [
            {'id': 'a', 'position': {'board': [1, -8, 0]}},
            {'id': 'b', 'position': {'board': [0, 1, -8]}},
            {'id': 'c', 'position': {'board': [0, -1, 8]}}]}
        decisions = [{'children': ['a', 'b']}, {'children': ['a', 'c']}]
        same_inventory(package, decisions)
        self.assertTrue(decisions[0]['same_inventory'])
        self.assertFalse(decisions[1]['same_inventory'])


if __name__ == '__main__':
    unittest.main()
