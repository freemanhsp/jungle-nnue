"""Independent risks: necessary filtering, target metadata, bridge exclusion."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from v201_fixtures import raw_row, write_npz
from jungle_nnue.data.katago_v201 import iter_npz_rows, decode_row
from jungle_nnue.data.paired_supervision import (numeric_arrays, coarse_indices, candidate,
    decoded, paired_metadata, isolate, feasibility)
from jungle_nnue.data.grouping import GameGroups


class PairedTests(unittest.TestCase):
    def base(self, extra=None):
        raw = raw_row(extra)
        g = list(raw.globals)
        g[28] = 1
        return replace(raw, globals=tuple(g))

    def test_candidate_filter_equivalent_and_numeric_suffix_supported(self):
        base = self.base()
        rows = [base]
        for col, value in ((0, 1), (6, 1), (26, 1), (28, 0)):
            g = list(base.globals); g[col] = value
            extra = {38: [(1, 7)]} if col == 0 else None
            rows.append(replace(self.base(extra), globals=tuple(g)))
        for col, value in ((33, 0), (52, 1), (25, 0)):
            t = list(base.targets); t[col] = value
            rows.append(replace(base, targets=tuple(t)))
        rows.append(self.base({6: [(1, 7), (0, 6)]}))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fixture.npz"
            write_npz(p, rows)
            a = numeric_arrays(p)
            actual = [i for i in coarse_indices(a) if candidate(decoded(a, i))]
            expected = [i for i, raw in iter_npz_rows(p) if candidate(decode_row(raw))]
            self.assertEqual(actual, [0])
            self.assertEqual(actual, expected)
            # NumPy's usual .npy suffix is also valid.
            import zipfile
            q = Path(tmp) / "suffix.npz"
            with zipfile.ZipFile(p) as z, zipfile.ZipFile(q, 'w') as out:
                for name in z.namelist(): out.writestr(name + '.npy', z.read(name))
            self.assertEqual(numeric_arrays(q)[0].shape, a[0].shape)
            with self.assertRaises(ValueError): numeric_arrays(p, max_rows=1)

    def test_hint_spatial_plane_and_soft_target_preserved(self):
        raw = self.base({39: [(2, 7)]})
        t = list(raw.targets); t[55] = 5; t[53] = 10
        raw = replace(raw, targets=tuple(t))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'f.npz'; write_npz(p, [raw])
            a = numeric_arrays(p); obs = decoded(a, 0)
            m = paired_metadata(a, 0, obs)
            self.assertTrue(m['metadata']['initial_hint_row'])
            self.assertEqual(m['metadata']['preanalysis_square'], 51)
            self.assertAlmostEqual(sum(m['search_wld']), 1)
            self.assertAlmostEqual(m['search_wld'][0], .6, places=6)
            with self.assertRaises(ValueError):
                paired_metadata(a, 0, replace(obs, search_target=(-1e-7, .4, .6000001)))

    def test_new_bridge_isolates_old_training_and_all_linked_e(self):
        groups = GameGroups()
        for game, board in [('a','x'),('b','y'),('c','z'),('d','x'),('d','y'),('e','w')]:
            groups.add(game, board)
        row = lambda game: {'source': {'game_hash':game}, 'group_id':game}
        result = isolate(groups, {'a','b','c'}, {'b','c'}, [row('a')], [row('c')], [row('d'),row('e')])
        self.assertEqual(result['train'], [])
        self.assertEqual([r['group_id'] for r in result['e']], ['e'])
        gate = feasibility(result, {'train':[row('a')], 'dev':[row('c')]},
            {'min_groups':{'train':1,'dev':1,'e':1},'min_retention':.9})
        self.assertEqual(gate['failures'], ['train_groups','train_retention'])


if __name__ == '__main__': unittest.main()
