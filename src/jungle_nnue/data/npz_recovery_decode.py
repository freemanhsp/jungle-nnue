"""Bounded vectorized V201 *observation* decoding for archive recovery.

This is format validation, not full-state/history reconstruction, target
compatibility, reachability, or legal-game verification. The accepted rows and
current-player-positive boards match ``katago_v201.decode_row``. Multiple pieces
of one signed rank remain decodable but are not standard inventory. Invalid
boards are zeroed, inventory is false, and the first rejection code is retained.

Rejection priority is ``REJECTION_ORDER`` below. It groups all planes within a
check, so an off-board bit in an early plane and padding in a later plane may
report padding first; both decoders reject. Numeric sums/comparisons use float64
to match scalar float32-to-Python-float decoding rather than float32 rounding.
``integer_field`` occurs twice: game hashes precede distributions, whereas
turn-index/visit integers follow distributions, matching the scalar decoder.

Only already-loaded numeric arrays are accepted. No ZIP/file I/O or source
target reuse is performed. Bit unpacking is bounded by ``chunk_rows``.
"""

import numpy as np

from .katago_v201 import DataFormatError, ON_BOARD, RIVER, TERRAIN


REJECTION_ORDER = (
    'nonfinite', 'binary_global', 'rule_flags', 'value_range', 'target_metadata',
    'packed_padding', 'off_board_plane', 'board_mask', 'terrain_orientation',
    'reserved_plane', 'piece_overlap', 'nonrat_in_river', 'own_den_occupied',
    'chosen_piece', 'preanalysis_plane', 'history_plane', 'integer_field',
    'value_distribution', 'integer_field',
)
_BINARY_GLOBALS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 23, 26, 27, 28, 29, 30, 31)
_RESERVED = (36, 37, *range(40, 48))
_ON_BOARD = np.array(sorted(ON_BOARD), dtype=np.intp)
_OFF_BOARD = np.array(sorted(set(range(88)) - ON_BOARD), dtype=np.intp)
_RIVER = np.array(sorted(RIVER), dtype=np.intp)
_RANKS = np.array((*range(1, 9), *range(-1, -9, -1)), dtype=np.int16)
_NONRATS = np.array((*range(1, 8), *range(9, 16)), dtype=np.intp)
_HASH_MAXIMUM = np.array([2**22 - 1, 2**22 - 1, 2**20 - 1] * 2, dtype=np.float64)
_TERRAIN_MASKS = {}
for _channel, _positions in TERRAIN.items():
    _expected = np.zeros(88, dtype=np.uint8)
    _expected[list(_positions)] = 1
    _TERRAIN_MASKS[_channel] = _expected


def _checked_arrays(arrays):
    if not isinstance(arrays, (list, tuple)) or len(arrays) != 3:
        raise DataFormatError('row_shape', 'expected packed, globals, targets arrays')
    expected = ((np.dtype('|u1'), (48, 11)), (np.dtype('<f4'), (64,)),
                (np.dtype('<f4'), (64,)))
    counts = []
    for array, (dtype, tail) in zip(arrays, expected):
        if not isinstance(array, np.ndarray) or array.dtype != dtype or not array.flags.c_contiguous:
            raise DataFormatError('npy_dtype_order', 'expected C-order uint8/little-endian float32 arrays')
        if array.ndim != len(tail) + 1 or array.shape[1:] != tail:
            raise DataFormatError('row_shape', 'expected N*48*11, N*64, N*64')
        counts.append(len(array))
    if len(set(counts)) != 1:
        raise DataFormatError('npz_rows', 'numeric array row counts differ')
    return counts[0]


def decode_arrays(arrays, chunk_rows=1024):
    """Decode validated numeric-array layouts without rowwise Python loops.

    ``valid`` answers only V201 format validity. ``standard_inventory`` is true
    only on valid rows with at most one piece of each of the 16 signed ranks.
    ``error_codes`` is an object array of reportable strings, empty when valid.
    """
    if type(chunk_rows) is not int or chunk_rows <= 0:
        raise ValueError('chunk_rows must be a positive integer')
    n = _checked_arrays(arrays)
    packed, globals_, targets = arrays
    boards = np.zeros((n, 63), dtype=np.int8)
    valid = np.ones(n, dtype=np.bool_)
    inventory = np.zeros(n, dtype=np.bool_)
    errors = np.full(n, '', dtype=object)
    for start in range(0, n, chunk_rows):
        stop = min(start + chunk_rows, n)
        g = globals_[start:stop].astype(np.float64)
        t = targets[start:stop].astype(np.float64)
        codes = errors[start:stop]

        def reject(mask, code):
            codes[(codes == '') & mask] = code

        reject(~(np.isfinite(g).all(axis=1) & np.isfinite(t).all(axis=1)), 'nonfinite')
        binary = g[:, _BINARY_GLOBALS]
        reject(~((binary == 0) | (binary == 1)).all(axis=1), 'binary_global')
        reject((g[:, 26] + g[:, 27] > 1) | (g[:, 28:32].sum(axis=1) > 1), 'rule_flags')
        reject((g[:, 25] < -1) | (g[:, 25] > 1) | (t[:, 57] < -1.000001) |
               (t[:, 57] > 1.000001) | (t[:, 25] < 0), 'value_range')
        reject(~((t[:, 33] == 0) | (t[:, 33] == 1)) |
               ~((t[:, 52] == 0) | (t[:, 52] == 1)) | (t[:, 63] != 1), 'target_metadata')
        p = packed[start:stop]
        reject(((p[:, :, -1] & 127) != 0).any(axis=1), 'packed_padding')
        bits = np.unpackbits(p, axis=2, bitorder='big')
        reject(bits[:, :, _OFF_BOARD].any(axis=(1, 2)), 'off_board_plane')
        reject(~bits[:, 0, _ON_BOARD].all(axis=1), 'board_mask')
        terrain_bad = np.zeros(stop - start, dtype=np.bool_)
        for channel, expected in _TERRAIN_MASKS.items():
            terrain_bad |= (bits[:, channel, :] != expected).any(axis=1)
        reject(terrain_bad, 'terrain_orientation')
        reject(bits[:, _RESERVED, :].any(axis=(1, 2)), 'reserved_plane')
        pieces = bits[:, 1:17, :][:, :, _ON_BOARD]
        reject((pieces.sum(axis=1) > 1).any(axis=1), 'piece_overlap')
        reject(pieces[:, _NONRATS, :][:, :, _RIVER].any(axis=(1, 2)), 'nonrat_in_river')
        board = (pieces * _RANKS[None, :, None]).sum(axis=1, dtype=np.int16).astype(np.int8)
        reject((board[:, 59] > 0) | (board[:, 3] < 0), 'own_den_occupied')
        chosen = bits[:, 38, _ON_BOARD]
        chosen_count = chosen.sum(axis=1)
        chosen_own_count = (chosen & (board > 0)).sum(axis=1)
        reject((chosen_count != g[:, 0]) | (chosen_own_count != chosen_count), 'chosen_piece')
        reject(bits[:, 39, _ON_BOARD].sum(axis=1) > 1, 'preanalysis_plane')
        history = bits[:, 22:36, :][:, :, _ON_BOARD].sum(axis=2)
        # Only exact active flags affect the lookup; bad flag rows are already rejected.
        loop_length = np.select([g[:, 28] == 1, g[:, 29] == 1, g[:, 30] == 1, g[:, 31] == 1],
                                [0, 7, 2, 5], default=7)
        beyond_loop = (np.arange(14) % 7)[None, :] >= loop_length[:, None]
        history_bad = ((history > 1).any(axis=1) |
                       ((history > 0) & beyond_loop).any(axis=1) |
                       (history[:, 1:7] > history[:, :6]).any(axis=1) |
                       (history[:, 8:14] > history[:, 7:13]).any(axis=1))
        reject(history_bad, 'history_plane')
        hashes = t[:, 41:47]
        reject(((hashes < 0) | (hashes > _HASH_MAXIMUM) |
                (hashes != np.floor(hashes))).any(axis=1), 'integer_field')
        for columns in (slice(0, 3), slice(16, 19)):
            values = t[:, columns]
            reject(((values < -1e-6) | (values > 1 + 1e-6)).any(axis=1) |
                   (np.abs(values.sum(axis=1) - 1) > 1e-5), 'value_distribution')
        # Scalar decode_row validates these integer fields after the distributions.
        for column in (51, 60):
            value = t[:, column]
            reject((value < 0) | (value != np.floor(value)), 'integer_field')
        accepted = codes == ''
        valid[start:stop] = accepted
        inventory[start:stop] = accepted & (pieces.sum(axis=2) <= 1).all(axis=1)
        board[~accepted] = 0
        boards[start:stop] = board
    return {'boards': boards, 'valid': valid, 'standard_inventory': inventory,
            'error_codes': errors}
