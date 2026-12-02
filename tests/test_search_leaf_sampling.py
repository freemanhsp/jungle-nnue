"""Artificial fixtures for call provenance, branch history and pool isolation."""
import copy
import unittest
from unittest.mock import patch

from jungle_nnue.data import search_leaf_sampling as sampling
from jungle_nnue.data.standard_dataset import family
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import Move, Position, Rules, initial_position, legal_moves
from jungle_nnue.engine.search import SearchResult
from jungle_nnue.engine.verification import digest, independent_moves, independent_play


class SearchLeafSamplingTests(unittest.TestCase):
    def sparse(self, ply=20, limit=400):
        board = [0] * 63
        board[46] = 3; board[16] = -4
        return Position(tuple(board), 1, ply, 0, Rules(limit, 200))

    def history(self, turns=21):
        game = Game(initial_position())
        for _ in range(turns):
            game.push(legal_moves(game.position)[0])
        return game

    def test_only_complete_second_layer_calls_with_pv_and_nonpv_paths(self):
        root = self.sparse()
        observed = []
        def constant(position):
            observed.append(position.to_dict())
            return 0.
        result = sampling.collect_leaves(root, constant, seed=19, max_nodes=10000)
        self.assertEqual(result['search']['completed_depth'], 2)
        self.assertGreater(result['depth_one_calls_ignored'], 0)
        self.assertEqual(result['depth_two_calls'], sum(p['ply'] == 22 for p in observed))
        self.assertTrue(result['leaves'])
        self.assertTrue(any(p['on_pv'] for p in result['leaves']))
        self.assertTrue(any(not p['on_pv'] for p in result['leaves']))
        expected = {digest(p) for p in observed if p['ply'] == 22}
        self.assertEqual({p['state_sha256'] for p in result['leaves']}, expected)
        for leaf in result['leaves']:
            state = root.to_dict()
            for move in leaf['path']:
                state = independent_play(state, move)
            self.assertEqual(state, leaf['position'])
        selected = sampling.collect_leaves(root, lambda p: 0., seed=19, max_nodes=10000)
        self.assertEqual(selected['selected'], result['selected'])

    def test_partial_iteration_discards_every_recorded_leaf(self):
        root = self.sparse()
        leaf = independent_play(independent_play(root.to_dict(), independent_moves(root.to_dict())[0]),
                                independent_moves(independent_play(root.to_dict(), independent_moves(root.to_dict())[0]))[0])
        def interrupted(position, evaluator, **kwargs):
            evaluator(Position.from_dict(leaf))
            return SearchResult(None, None, 1, 3, 1, 0., 'node_budget', ())
        with patch.object(sampling, 'search', interrupted):
            result = sampling.collect_leaves(root, lambda p: 0., seed=7)
        self.assertEqual(result['depth_two_calls'], 1)
        self.assertEqual(result['discarded_incomplete_calls'], 1)
        self.assertEqual(result['leaves'], [])
        self.assertIsNone(result['selected'])

    def test_callback_same_board_with_wrong_counters_is_not_a_valid_path(self):
        root = self.sparse()
        child = independent_play(root.to_dict(), independent_moves(root.to_dict())[0])
        leaf = independent_play(child, independent_moves(child)[0])
        leaf['no_capture'] += 1
        def wrong_state(position, evaluator, **kwargs):
            evaluator(Position.from_dict(leaf))
            return SearchResult(None, 0., 2, 3, 1, 0., 'max_depth', ())
        with patch.object(sampling, 'search', wrong_state):
            with self.assertRaisesRegex(ValueError, 'complete-state path'):
                sampling.collect_leaves(root, lambda p: 0., seed=7)

    def test_terminal_endpoint_does_not_displace_eight_nonterminal_anchors(self):
        board = [0] * 63; board[62] = 3; board[0] = -4
        game = Game(Position(tuple(board), rules=Rules(28, 200)))
        cycle = [Move(62, 61), Move(0, 1), Move(61, 62), Move(1, 0)]
        while game.position.ply < 28:
            game.push(cycle[game.position.ply % 4])
        selected = sampling.anchors(game)
        self.assertEqual(len(selected), 8)
        self.assertTrue(all(17 <= slot <= 27 for slot in selected))
        self.assertNotIn(28, selected)

    def test_request_preserves_root_history_and_both_search_moves(self):
        game = self.history(); slot = 17
        episode = {'id': 'fixture', 'log': game.to_dict()}
        root = game.positions[slot].to_dict()
        first = list(independent_moves(root)[0]); child = independent_play(root, first)
        second = list(independent_moves(child)[0]); leaf = independent_play(child, second)
        candidate = sampling._candidate('leaf', episode, slot, root, leaf, 'search-leaf', 'L', [first, second], 'parent')
        req = sampling.request(candidate, episode)
        self.assertEqual(req['moves'], [m['move'] for m in game.to_dict()['moves'][:slot]] + [first, second])
        self.assertEqual(len(req['moves']), 19)
        self.assertEqual(req['visits'], 64)
        changed = copy.deepcopy(candidate); changed['position']['no_capture'] += 1
        with self.assertRaisesRegex(ValueError, 'full path/state'):
            sampling.request(changed, episode)
        changed = copy.deepcopy(candidate); changed['slot'] += 1
        with self.assertRaisesRegex(ValueError, 'root history'):
            sampling.request(changed, episode)

    def test_unsampled_pool_midpoint_is_protected_and_cannot_bridge_roles(self):
        game = self.history(); slot = 17
        episode = {'id': 'train', 'role': 'train', 'log': game.to_dict()}
        root = game.positions[slot].to_dict()
        game_families = {family(p) for p in game.positions[17:]}
        alternatives = [(list(m), independent_play(root, m)) for m in independent_moves(root)]
        first, child = next((m, p) for m, p in alternatives if family(Position.from_dict(p)) not in game_families)
        second = list(independent_moves(child)[0]); leaf = independent_play(child, second)
        pool = {'episode_id': 'train', 'slot': slot, 'leaves': [{'path': [first, second], 'position': leaf}]}
        protected = {family(Position.from_dict(child))}
        # The leaf is not a selected candidate.  Its hidden path midpoint still
        # quarantines the entire source episode before either arm is selected.
        plan = sampling.split_plan([episode], [], [pool], protected)
        self.assertEqual(plan['quarantined'], {'train': 'historical_family'})
        self.assertFalse(plan['assignments'])
        confirm = {**episode, 'id': 'confirm', 'role': 'confirmation'}
        plan = sampling.split_plan([episode, confirm], [], [pool], set())
        self.assertEqual(plan['quarantined'], {'train': 'cross_role_component'})
        self.assertEqual(plan['roles']['confirmation']['components'], 1)
        plan = sampling.split_plan([episode, confirm], [], [pool], protected)
        self.assertFalse(plan['assignments'])
        self.assertEqual(plan['quarantined'], {'train': 'historical_family', 'confirm': 'historical_family'})

    def test_dev_and_confirmation_have_identical_natural_plus_one_uniform_scope(self):
        game = self.history()
        episodes = [{'id': role, 'seed': 31, 'role': role, 'log': game.to_dict(), 'anchor_slots': [17]}
                    for role in ('dev', 'confirmation')]
        candidates, decisions, pools = sampling.candidate_pool(episodes, lambda p: 0.,
                                                               {'seed': 9, 'search_nodes': 100000})
        for episode in episodes:
            rows = [c for c in candidates if c['episode_id'] == episode['id']]
            self.assertEqual({c['kind'] for c in rows}, {'anchor', 'search-leaf', 'natural', 'uniform-alternative'})
            children = [c for c in rows if c['arm'] == 'decision']
            self.assertEqual(len(children), 2)
            self.assertEqual(next(c['move'] for c in children if c['kind'] == 'natural'), game.moves[17].to_list())
            self.assertTrue(all(len(c['path']) == 1 for c in children))
        self.assertEqual([len(d['children']) for d in decisions], [2, 2])
        self.assertEqual(len(pools), 2)

    def test_complete_scripted_fixture_verifies_without_model_or_teacher(self):
        # A literal reversible four-move script reaches the standard 200
        # noncapture limit.  It is a rule fixture, not an experimental game.
        game = Game(initial_position())
        cycle = [Move(62, 61), Move(0, 1), Move(61, 62), Move(1, 0)]
        for index in range(200):
            game.push(cycle[index % 4])
        slots = sampling.anchors(game)
        episode = {'id': 'scripted', 'role': 'train', 'log': game.to_dict(), 'anchor_slots': slots}
        candidates = [sampling._candidate(f'scripted-t{s}', episode, s, game.positions[s].to_dict(),
                       game.positions[s].to_dict(), 'anchor', 'O', []) for s in slots]
        package = {'schema': sampling.SCHEMA, 'games': [episode], 'candidates': candidates, 'leaf_pools': []}
        self.assertEqual(sampling.verify_generation(package), 200)
        self.assertEqual(len(slots), 8)
        changed = copy.deepcopy(package)
        changed['candidates'][0]['root_position']['no_capture'] -= 1
        with self.assertRaisesRegex(ValueError, 'original history'):
            sampling.verify_generation(changed)

    def test_train_caps_and_uniform_six_row_fallback_are_paired(self):
        def package(groups, rows):
            episodes = []; candidates = []; assignments = {}
            for i in range(groups):
                name = f'e{i}'
                episodes.append({'id': name, 'seed': 100 + i, 'round_index': i, 'profile_index': 0})
                assignments[name] = {'role': 'train', 'group_id': name}
                for slot in range(17, 17 + rows):
                    base = {'episode_id': name, 'slot': slot, 'piece_bin': '1-8', 'phase': '17-63'}
                    identifier = name + f'-t{slot}'
                    candidates += [{**base, 'id': identifier, 'arm': 'O'},
                                   {**base, 'id': identifier + '-L', 'parent_id': identifier, 'arm': 'L'}]
            return {'games': episodes, 'candidates': candidates, 'split_plan': {'assignments': assignments}}
        result = sampling.select_training(package(3, 7), {'max_components': 2, 'rows_per_component': 8,
                                                        'fallback_rows_per_component': 6})
        self.assertTrue(result['ready'])
        self.assertEqual(result['groups'], ['e0', 'e1'])
        self.assertEqual(result['rows_per_component'], 6)
        self.assertEqual(len(result['candidate_ids']['O']), 12)
        self.assertEqual([c + '-L' for c in result['candidate_ids']['O']], result['candidate_ids']['L'])
        result = sampling.select_training(package(65, 8), {})
        self.assertEqual(result['components'], 64)
        self.assertEqual(len(result['candidate_ids']['L']), 512)
        result = sampling.select_training(package(1, 5), {'max_components': 1})
        self.assertFalse(result['ready'])
        self.assertEqual(result['candidate_ids'], {'O': [], 'L': []})


if __name__ == '__main__':
    unittest.main()
