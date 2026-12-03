"""Generated V201 fixtures only; no real archives, labels, or teacher calls."""

from dataclasses import replace
import unittest

import numpy as np

from jungle_nnue.data.katago_v201 import DataFormatError, RawRow, decode_row
from jungle_nnue.data.npz_recovery_decode import decode_arrays
from v201_fixtures import raw_row


def arrays(rows):
    n = len(rows)
    packed = np.frombuffer(b''.join(row.packed for row in rows), dtype=np.uint8).copy().reshape(n, 48, 11)
    globals_ = np.array([row.globals for row in rows], dtype='<f4').reshape(n, 64)
    targets = np.array([row.targets for row in rows], dtype='<f4').reshape(n, 64)
    return [packed, globals_, targets]


def scalar_row(data, index):
    return RawRow(data[0][index].tobytes(), tuple(map(float, data[1][index])),
                  tuple(map(float, data[2][index])))


def numeric(row, *, globals_=None, targets=None):
    g, t = list(row.globals), list(row.targets)
    for column, value in (globals_ or {}).items():
        g[column] = value
    for column, value in (targets or {}).items():
        t[column] = value
    return replace(row, globals=tuple(g), targets=tuple(t))


class RecoveryDecodeTests(unittest.TestCase):
    def assert_scalar_equivalent(self, data, chunk_rows=3):
        result = decode_arrays(data, chunk_rows=chunk_rows)
        self.assertEqual(result['boards'].dtype, np.dtype('int8'))
        self.assertEqual(result['valid'].dtype, np.dtype('bool'))
        self.assertEqual(result['standard_inventory'].dtype, np.dtype('bool'))
        self.assertEqual(result['error_codes'].dtype, np.dtype('object'))
        for i in range(len(data[0])):
            with self.subTest(row=i):
                try:
                    obs = decode_row(scalar_row(data, i))
                except DataFormatError:
                    self.assertFalse(result['valid'][i])
                    self.assertFalse(result['standard_inventory'][i])
                    self.assertTrue(result['error_codes'][i])
                    self.assertFalse(result['boards'][i].any())
                else:
                    self.assertTrue(result['valid'][i])
                    self.assertEqual(result['error_codes'][i], '')
                    self.assertEqual(result['boards'][i].tolist(), list(obs.board))
                    self.assertEqual(result['standard_inventory'][i], obs.standard_inventory)
        return result

    def test_valid_views_inventory_partial_history_and_stage(self):
        rows = [raw_row(), raw_row({1: [(1, 3)], 9: [(4, 4)]}),
                raw_row({6: [(1, 7), (2, 7)]}),
                raw_row({1: [(3, 0)], 9: [(3, 8)]}),
                numeric(raw_row({38: [(1, 7)], 39: [(2, 7)]}), globals_={0: 1}),
                numeric(raw_row({22: [(1, 7)], 23: [(2, 7)], 29: [(5, 1)]}),
                        globals_={7: 1, 27: 1, 31: 1, 25: -.4}),
                numeric(raw_row({22: [(1, 7)], 23: [(2, 7)], 29: [(5, 1)]}),
                        globals_={30: 1}),
                numeric(raw_row(), globals_={28: 1})]
        result = self.assert_scalar_equivalent(arrays(rows))
        self.assertTrue(result['valid'].all())
        self.assertEqual(result['boards'][1, 22], 1)
        self.assertEqual(result['boards'][1, 32], -1)
        self.assertFalse(result['standard_inventory'][2])
        self.assertTrue(result['standard_inventory'][0])

    def test_spatial_format_failures_remain_rejected(self):
        base = raw_row()
        padding = bytearray(base.packed); padding[47 * 11 + 10] |= 1
        rows = [replace(base, packed=bytes(padding)),
                raw_row({6: [(7, 7)]}), raw_row({0: [(1, 1)]}),
                raw_row({17: [(3, 0)]}), raw_row({40: [(0, 1)]}),
                raw_row({1: [(1, 7)]}), raw_row({2: [(1, 3)]}),
                raw_row({1: [(3, 8)]}), raw_row({9: [(3, 0)]}),
                raw_row({38: [(1, 7)]}), numeric(base, globals_={0: 1}),
                numeric(raw_row({38: [(5, 1)]}), globals_={0: 1}),
                numeric(raw_row({38: [(1, 7), (2, 7)]}), globals_={0: 1}),
                raw_row({39: [(1, 7), (2, 7)]}),
                raw_row({22: [(1, 7), (2, 7)]}), raw_row({23: [(1, 7)]}),
                raw_row({30: [(1, 7)]}),
                numeric(raw_row({22: [(1, 7)]}), globals_={28: 1}),
                numeric(raw_row({24: [(1, 7)]}), globals_={30: 1}),
                numeric(raw_row({34: [(1, 7)]}), globals_={31: 1})]
        result = self.assert_scalar_equivalent(arrays(rows), chunk_rows=4)
        self.assertFalse(result['valid'].any())
        self.assertEqual(result['error_codes'][0], 'packed_padding')
        self.assertEqual(result['error_codes'][1], 'off_board_plane')

    def test_numeric_constraints_tolerances_and_exact_hash_integers(self):
        base = raw_row()
        rows = [numeric(base, globals_={c: .5})
                for c in (0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 23, 26, 27, 28, 29, 30, 31)]
        rows += [numeric(base, globals_={26: 1, 27: 1}),
                 numeric(base, globals_={28: 1, 31: 1}),
                 numeric(base, globals_={25: 1.0001}),
                 numeric(base, globals_={25: -1.0001}),
                 numeric(base, targets={57: 1.00001}),
                 numeric(base, targets={57: -1.00001}),
                 numeric(base, targets={25: -1}),
                 numeric(base, targets={33: .5}), numeric(base, targets={52: 2}),
                 numeric(base, targets={63: 0}),
                 numeric(base, targets={0: .2}),
                 numeric(base, targets={16: -.00001, 17: 1.00001, 18: 0}),
                 numeric(base, targets={0: 0, 1: 1.00002, 2: 0}),
                 numeric(base, targets={41: .5}), numeric(base, targets={42: -1}),
                 numeric(base, targets={41: 2**22}), numeric(base, targets={43: 2**20}),
                 numeric(base, targets={44: 2**22}), numeric(base, targets={46: 2**20}),
                 numeric(base, targets={51: .5}), numeric(base, targets={60: -1}),
                 numeric(base, globals_={63: float('nan')}),
                 numeric(base, targets={50: float('inf')})]
        boundary_rows = [
            numeric(base, targets={0: -.0000009, 1: 1.0000009, 2: 0}),
            numeric(base, targets={16: -.0000009, 17: 1.0000009, 18: 0}),
            numeric(base, targets={57: 1.0000009, 25: 0}),
            numeric(base, targets={41: 2**22 - 1, 42: 2**22 - 1, 43: 2**20 - 1,
                                  44: 2**22 - 1, 45: 2**22 - 1, 46: 2**20 - 1}),
            numeric(base, targets={51: 2**30, 60: 2**30}),
            numeric(base, globals_={25: -1}, targets={57: -1.0000009})]
        data = arrays([*rows, *boundary_rows])
        result = self.assert_scalar_equivalent(data, chunk_rows=7)
        self.assertFalse(result['valid'][:len(rows)].any())
        self.assertTrue(result['valid'][len(rows):].all())

    def test_chunk_boundaries_and_generated_bit_changes_match_scalar(self):
        data = arrays([raw_row() for _ in range(131)])
        rng = np.random.default_rng(1729)
        for i in range(1, len(data[0])):
            channel, byte, bit = (int(rng.integers(48)), int(rng.integers(11)), int(rng.integers(8)))
            data[0][i, channel, byte] ^= np.uint8(1 << bit)
        originals = [a.copy() for a in data]
        expected = self.assert_scalar_equivalent(data, chunk_rows=1)
        for chunk in (7, 1024):
            result = decode_arrays(data, chunk_rows=chunk)
            for key in expected:
                np.testing.assert_array_equal(result[key], expected[key])
        for actual, original in zip(data, originals):
            np.testing.assert_array_equal(actual, original)

    def test_array_layout_boundary_and_empty_result(self):
        empty = decode_arrays(arrays([]))
        self.assertEqual(empty['boards'].shape, (0, 63))
        self.assertEqual(empty['valid'].shape, (0,))
        data = arrays([raw_row()])
        for wrong in ([data[0], data[1]],
                      [data[0].astype('int16'), data[1], data[2]],
                      [data[0], data[1].astype('float64'), data[2]],
                      [data[0][:, :47], data[1], data[2]],
                      [data[0], data[1], np.empty((0, 64), dtype='<f4')],
                      [data[0], np.zeros((64, 1), dtype='<f4'), data[2]]):
            with self.subTest(shapes=[a.shape for a in wrong]), self.assertRaises(DataFormatError):
                decode_arrays(wrong)
        noncontiguous = arrays([raw_row(), raw_row(), raw_row()])
        with self.assertRaises(DataFormatError):
            decode_arrays([a[::2] for a in noncontiguous])
        for chunk in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                decode_arrays(data, chunk_rows=chunk)


if __name__ == '__main__':
    unittest.main()
