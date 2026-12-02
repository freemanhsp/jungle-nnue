import unittest
from jungle_nnue.data.search_leaf_labels import component_weights, request_identity, selected_candidates


class SearchLeafLabelTests(unittest.TestCase):
    def test_explicit_strata_mass_is_independent_of_old_sample_kind(self):
        rows = [{'group_id': 'a', 'arm': 'O', 'sample_kind': 'anchor'}] * 2
        rows += [{'group_id': 'a', 'arm': 'L', 'sample_kind': 'search-leaf'}]
        rows += [{'group_id': 'b', 'arm': 'decision', 'sample_kind': 'branch'}] * 3
        rows = component_weights([dict(r) for r in rows])
        self.assertAlmostEqual(sum(r['weight'] for r in rows if r['group_id'] == 'a'), 1)
        self.assertAlmostEqual(sum(r['weight'] for r in rows if r['group_id'] == 'b'), 1)
        self.assertAlmostEqual(sum(r['weight'] for r in rows if r['arm'] == 'O'), .5)
        self.assertAlmostEqual(sum(r['weight'] for r in rows if r['arm'] == 'L'), .5)

    def test_cache_ignores_only_identity_and_binds_history_budget_and_teacher(self):
        req = {'id': 'one', 'initial': {'no_capture': 0}, 'moves': [[0, 7]], 'mode': 'root', 'visits': 64}
        key = request_identity(req, 'teacher-v1')
        self.assertEqual(key, request_identity({**req, 'id': 'two'}, 'teacher-v1'))
        self.assertNotEqual(key, request_identity({**req, 'moves': [[0, 1]]}, 'teacher-v1'))
        self.assertNotEqual(key, request_identity({**req, 'visits': 32}, 'teacher-v1'))
        self.assertNotEqual(key, request_identity(req, 'teacher-v2'))

    def test_training_label_list_never_includes_confirmation(self):
        package = {'split_plan': {'assignments': {'t': {'role': 'train'}, 'd': {'role': 'dev'}, 'c': {'role': 'confirmation'}}},
                   'training_selection': {'candidate_ids': {'O': ['t-O'], 'L': ['t-L']}},
                   'candidates': [{'id': i, 'episode_id': e} for i, e in [('t-O', 't'), ('t-L', 't'), ('t-unused', 't'), ('d-O', 'd'), ('c-O', 'c')]]}
        self.assertEqual([c['id'] for c in selected_candidates(package)], ['t-O', 't-L', 'd-O'])
        self.assertEqual([c['id'] for c in selected_candidates(package, True)], ['c-O'])


if __name__ == '__main__':
    unittest.main()
