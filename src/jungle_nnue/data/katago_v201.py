"""Stream the fixed V201 format into player-relative observations.

Only the three numeric arrays needed for value auditing are read. Coordinates
are x=0..6, y=0..8, with the player-to-move den at (3, 8). This is an
observation adapter, not a legal-position or complete-history reconstruction.
"""

from __future__ import annotations

import ast
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import struct
from typing import BinaryIO, Iterator
import zipfile

ADAPTER_VERSION = "katago-v201-observation-v1"
PIECE_NAMES = ("empty", "rat", "cat", "dog", "wolf", "leopard", "tiger", "lion", "elephant")
COMMON_GLOBAL_COLUMNS = (*range(8, 22), 23, 24, 25)
LOOP_LENGTHS = {"seventhree": 7, "none": 0, "repeatend": 7, "twoone": 2, "fivetwo": 5}
FLOAT_ROW = struct.Struct("<64f")
ON_BOARD = frozenset(y * 9 + x for y in range(9) for x in range(7))
RIVER = frozenset(y * 7 + x for y in (3, 4, 5) for x in (1, 2, 4, 5))
TERRAIN = {
    17: frozenset((3 + 8 * 9,)),
    18: frozenset((3,)),
    19: frozenset((3 + 7 * 9, 2 + 8 * 9, 4 + 8 * 9)),
    20: frozenset((3 + 9, 2, 4)),
    21: frozenset(y * 9 + x for y in (3, 4, 5) for x in (1, 2, 4, 5)),
}
SET_BITS = tuple(tuple(i for i in range(8) if value & (128 >> i)) for value in range(256))


class DataFormatError(ValueError):
    """An unsupported container or invalid observation; code is reportable."""

    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class RawRow:
    packed: bytes
    globals: tuple[float, ...]
    targets: tuple[float, ...]


@dataclass(frozen=True)
class Observation:
    board: tuple[int, ...]  # +rank: player to move; -rank: opponent
    stage: int
    scoring: int
    draw: str
    loop: str
    history: tuple[tuple[int, ...], ...]  # plane order 22..35; square=y*7+x
    common_globals: tuple[float, ...]
    chosen_square: int | None
    outcome: tuple[float, float, float]  # win, loss, noResult, player to move
    search_target: tuple[float, float, float]
    raw_nn_winloss: float
    row_weight: float
    game_hash: str
    turn_index: int
    hit_turn_limit: bool
    target_origin: str  # derived from C33 only for the pinned writer
    visits: int
    preanalysis_result: tuple[float, ...]

    @property
    def draw_utility(self) -> float:
        return self.common_globals[-1]

    @property
    def standard_inventory(self) -> bool:
        pieces = [piece for piece in self.board if piece]
        return len(pieces) == len(set(pieces))

    def board_family(self) -> str:
        """Conservative board-only group, including left/right reflection."""
        return board_family(self.board, self.scoring, self.draw, self.loop)


def board_family(board, scoring: int, draw: str, loop: str) -> str:
    """Same conservative identity for decoded and previously prepared boards."""
    direct = bytes(piece + 8 for piece in board)
    reflected = bytes(board[y * 7 + 6 - x] + 8 for y in range(9) for x in range(7))
    prefix = f"{scoring}:{draw}:{loop}:".encode("ascii")
    return hashlib.sha256(prefix + min(direct, reflected)).hexdigest()


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise DataFormatError("truncated_array", f"expected {size} bytes, got {len(data)}")
    return data


def _read_header(stream: BinaryIO, expected_dtype: str, tail_shape: tuple[int, ...], file_size: int) -> int:
    if _read_exact(stream, 6) != b"\x93NUMPY":
        raise DataFormatError("npy_magic", "not an NPY array")
    version = _read_exact(stream, 2)
    if version not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
        raise DataFormatError("npy_version", repr(version))
    size_format = "<H" if version[0] == 1 else "<I"
    length_size = struct.calcsize(size_format)
    length = struct.unpack(size_format, _read_exact(stream, length_size))[0]
    if length > 65536:
        raise DataFormatError("npy_header_size", str(length))
    try:
        encoding = "utf-8" if version[0] == 3 else "latin1"
        header = ast.literal_eval(_read_exact(stream, length).decode(encoding))
    except (SyntaxError, ValueError, UnicodeError) as error:
        raise DataFormatError("npy_header", str(error)) from error
    if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
        raise DataFormatError("npy_header", "expected dtype, order and shape")
    if header["descr"] != expected_dtype or header["fortran_order"] is not False:
        raise DataFormatError("npy_dtype_order", "only fixed little-endian float32/uint8 C-order arrays are supported")
    shape = header["shape"]
    if (not isinstance(shape, tuple) or len(shape) != len(tail_shape) + 1
            or any(type(d) is not int or d < 0 for d in shape) or shape[1:] != tail_shape):
        raise DataFormatError("npy_shape", repr(shape))
    item_size = 4 if expected_dtype == "<f4" else 1
    payload_bytes = math.prod(shape) * item_size
    if payload_bytes > 256 * 2**20:
        raise DataFormatError("npy_array_size", "audit array exceeds 256 MiB bound")
    if file_size != 8 + length_size + length + payload_bytes:
        raise DataFormatError("npy_payload_size", "ZIP member size differs from NPY shape")
    return shape[0]


def iter_npz_rows(path: Path, *, max_rows: int | None = None) -> Iterator[tuple[int, RawRow]]:
    """No extraction or pickle; bounded buffers, and a documented prefix cap."""
    if max_rows is not None and (type(max_rows) is not int or max_rows <= 0):
        raise ValueError("max_rows must be a positive integer")
    with ExitStack() as stack:
        source = stack.enter_context(zipfile.ZipFile(path))
        specs = (("binaryInputNCHWPacked", "|u1", (48, 11)),
                 ("globalInputNC", "<f4", (64,)),
                 ("globalTargetsNC", "<f4", (64,)))
        streams, counts = [], []
        names = source.namelist()
        for name, dtype, shape in specs:
            matches = [entry for entry in names if entry in (name, name + ".npy")]
            if len(matches) != 1:
                raise DataFormatError("npz_member", f"expected exactly one {name} array")
            info = source.getinfo(matches[0])
            stream = stack.enter_context(source.open(info))
            counts.append(_read_header(stream, dtype, shape, info.file_size))
            streams.append(stream)
        if len(set(counts)) != 1 or not counts[0]:
            raise DataFormatError("npz_rows", f"empty or mismatched row counts: {counts}")
        checked = min(counts[0], max_rows) if max_rows is not None else counts[0]
        for index in range(checked):
            yield index, RawRow(_read_exact(streams[0], 528),
                                FLOAT_ROW.unpack(_read_exact(streams[1], 256)),
                                FLOAT_ROW.unpack(_read_exact(streams[2], 256)))
        # Read through EOF for uncapped files; ZipExtFile then checks each member CRC.
        if checked == counts[0]:
            for stream in streams:
                if stream.read(1):
                    raise DataFormatError("npy_trailing_bytes", "unexpected payload after final row")


def _integer(value: float, name: str, maximum: int | None = None) -> int:
    if not math.isfinite(value) or value < 0 or value != int(value) or (maximum is not None and value > maximum):
        raise DataFormatError("integer_field", f"{name}={value}")
    return int(value)


def _distribution(values: tuple[float, ...], name: str) -> tuple[float, float, float]:
    if any(value < -1e-6 or value > 1 + 1e-6 for value in values) or abs(sum(values) - 1) > 1e-5:
        raise DataFormatError("value_distribution", f"{name}={values}")
    return values  # type: ignore[return-value]


def decode_row(raw: RawRow) -> Observation:
    if len(raw.packed) != 528 or len(raw.globals) != 64 or len(raw.targets) != 64:
        raise DataFormatError("row_shape", "expected 528 packed bytes and two 64-float vectors")
    g, t = raw.globals, raw.targets
    if not all(math.isfinite(value) for value in (*g, *t)):
        raise DataFormatError("nonfinite", "global input or target contains NaN/Inf")
    for column in (0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 23, 26, 27, 28, 29, 30, 31):
        if g[column] not in (0, 1):
            raise DataFormatError("binary_global", f"globalInput[{column}]={g[column]}")
    if g[26] + g[27] > 1 or sum(g[28:32]) > 1:
        raise DataFormatError("rule_flags", "conflicting draw or loop indicators")
    if not -1 <= g[25] <= 1 or not -1.000001 <= t[57] <= 1.000001 or t[25] < 0:
        raise DataFormatError("value_range", "utility, raw NN value or row weight outside bounds")
    if t[33] not in (0, 1) or t[52] not in (0, 1) or t[63] != 1:
        raise DataFormatError("target_metadata", "invalid turn-limit flag or unsupported metadata version")
    planes = []
    for channel in range(48):
        bits = raw.packed[channel * 11:(channel + 1) * 11]
        if bits[-1] & 127:
            raise DataFormatError("packed_padding", f"nonzero trailing bits in plane {channel}")
        positions = tuple(byte * 8 + bit for byte, value in enumerate(bits) for bit in SET_BITS[value])
        if any(position not in ON_BOARD for position in positions):
            raise DataFormatError("off_board_plane", f"plane {channel}")
        planes.append(positions)
    if frozenset(planes[0]) != ON_BOARD:
        raise DataFormatError("board_mask", "expected the fixed 7x9 board padded to 9x9")
    for channel, expected in TERRAIN.items():
        if frozenset(planes[channel]) != expected:
            raise DataFormatError("terrain_orientation", f"unexpected terrain in plane {channel}")
    for channel in (36, 37, *range(40, 48)):
        if planes[channel]:
            raise DataFormatError("reserved_plane", f"plane {channel} is not zero")
    board = [0] * 63
    for channel in range(1, 17):
        rank = (channel - 1) % 8 + 1
        for position in planes[channel]:
            square = (position // 9) * 7 + position % 9
            if board[square]:
                raise DataFormatError("piece_overlap", f"square {square}")
            if square in RIVER and rank != 1:
                raise DataFormatError("nonrat_in_river", f"rank {rank} at square {square}")
            board[square] = rank if channel <= 8 else -rank
    if board[59] > 0 or board[3] < 0:
        raise DataFormatError("own_den_occupied", "piece in its own den")
    stage = int(g[0])
    if len(planes[38]) != stage:
        raise DataFormatError("chosen_piece", "stage and chosen-piece plane disagree")
    chosen = None
    if stage:
        position = planes[38][0]
        chosen = (position // 9) * 7 + position % 9
        if board[chosen] <= 0:
            raise DataFormatError("chosen_piece", "chosen piece does not belong to player to move")
    if len(planes[39]) > 1:
        raise DataFormatError("preanalysis_plane", "multiple only-move locations")
    loop = next((name for column, name in ((28, "none"), (29, "repeatend"),
                 (30, "twoone"), (31, "fivetwo")) if g[column]), "seventhree")
    history = []
    for channel in range(22, 36):
        if len(planes[channel]) > 1 or (channel - 22) % 7 >= LOOP_LENGTHS[loop] and planes[channel]:
            raise DataFormatError("history_plane", f"invalid history in plane {channel}")
        history.append(tuple((p // 9) * 7 + p % 9 for p in planes[channel]))
    for start in (0, 7):
        lengths = [len(h) for h in history[start:start + 7]]
        if lengths != sorted(lengths, reverse=True):
            raise DataFormatError("history_plane", "history must be a nonempty prefix")
    hash_chunks = [_integer(t[c], f"game_hash[{c}]", (1 << (20 if c in (43, 46) else 22)) - 1)
                   for c in range(41, 47)]
    hash_parts = [hash_chunks[i] | hash_chunks[i + 1] << 22 | hash_chunks[i + 2] << 44 for i in (0, 3)]
    return Observation(
        tuple(board), stage, int(g[6]) + 2 * int(g[7]),
        "count" if g[26] else "weight" if g[27] else "draw", loop,
        tuple(history), tuple(g[c] for c in COMMON_GLOBAL_COLUMNS), chosen,
        _distribution(t[:3], "final"), _distribution(t[16:19], "immediate_search"),
        t[57], t[25], f"{hash_parts[0]:016x}{hash_parts[1]:016x}",
        _integer(t[51], "turn_index"), bool(t[52]), "main_game" if t[33] else "side_search",
        _integer(t[60], "visits"), tuple(g[1:6]),
    )


def render_board(board: tuple[int, ...]) -> str:
    """Human inspection only; y increases down, uppercase is player to move."""
    symbols = ".RCDWPTLE"
    lines = ["    a b c d e f g"]
    for y in range(9):
        row = []
        for x in range(7):
            piece = board[y * 7 + x]
            symbol = symbols[abs(piece)]
            row.append(symbol if piece >= 0 else symbol.lower())
        lines.append(f"y{y}: " + " ".join(row))
    return "\n".join(lines)
