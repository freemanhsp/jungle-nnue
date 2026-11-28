"""
Constants for Dou Shou Qi engine
"""

from enum import IntEnum
from typing import Final

BOARD_COLS: Final[int] = 7
BOARD_ROWS: Final[int] = 9
BOARD_SIZE: Final[int] = BOARD_COLS * BOARD_ROWS


class Piece(IntEnum):
    EMPTY = 0
    ELEPHANT = 8
    LION = 7
    TIGER = 6
    LEOPARD = 5
    WOLF = 4
    DOG = 3
    CAT = 2
    RAT = 1
    
    ELEPHANT_RED = -8
    LION_RED = -7
    TIGER_RED = -6
    LEOPARD_RED = -5
    WOLF_RED = -4
    DOG_RED = -3
    CAT_RED = -2
    RAT_RED = -1


class Side(IntEnum):
    BLUE = 1
    RED = -1


class Terrain(IntEnum):
    LAND = 0
    RIVER = 1
    TRAP = 2
    DEN = 3


PIECE_VALUES = {
    Piece.ELEPHANT: 1000,
    Piece.LION: 900,
    Piece.TIGER: 800,
    Piece.LEOPARD: 700,
    Piece.WOLF: 600,
    Piece.DOG: 500,
    Piece.CAT: 400,
    Piece.RAT: 100,
    Piece.ELEPHANT_RED: -1000,
    Piece.LION_RED: -900,
    Piece.TIGER_RED: -800,
    Piece.LEOPARD_RED: -700,
    Piece.WOLF_RED: -600,
    Piece.DOG_RED: -500,
    Piece.CAT_RED: -400,
    Piece.RAT_RED: -100,
}

PIECE_SYMBOLS = {
    Piece.EMPTY: '.',
    Piece.ELEPHANT: 'E',
    Piece.LION: 'L',
    Piece.TIGER: 'T',
    Piece.LEOPARD: 'P',
    Piece.WOLF: 'W',
    Piece.DOG: 'D',
    Piece.CAT: 'C',
    Piece.RAT: 'R',
    Piece.ELEPHANT_RED: 'e',
    Piece.LION_RED: 'l',
    Piece.TIGER_RED: 't',
    Piece.LEOPARD_RED: 'p',
    Piece.WOLF_RED: 'w',
    Piece.DOG_RED: 'd',
    Piece.CAT_RED: 'c',
    Piece.RAT_RED: 'r',
}

SYMBOL_TO_PIECE = {v: k for k, v in PIECE_SYMBOLS.items()}

TERRAIN_MAP = [[Terrain.LAND for _ in range(BOARD_COLS)] for _ in range(BOARD_ROWS)]

RIVER_POSITIONS = [
    (3, 1), (3, 2), (3, 4), (3, 5),
    (4, 1), (4, 2), (4, 4), (4, 5),
    (5, 1), (5, 2), (5, 4), (5, 5),
]

for row, col in RIVER_POSITIONS:
    TERRAIN_MAP[row][col] = Terrain.RIVER

TRAP_POSITIONS = {
    Side.BLUE: [(8, 2), (8, 4), (7, 3)],
    Side.RED: [(0, 2), (0, 4), (1, 3)],
}

DEN_POSITIONS = {
    Side.BLUE: (8, 3),
    Side.RED: (0, 3),
}

for side, traps in TRAP_POSITIONS.items():
    for row, col in traps:
        TERRAIN_MAP[row][col] = Terrain.TRAP

for side, (row, col) in DEN_POSITIONS.items():
    TERRAIN_MAP[row][col] = Terrain.DEN

DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]

JUMP_DIRS = {
    'horizontal': [(0, -1), (0, 1)],
    'vertical': [(-1, 0), (1, 0)],
}

RIVER_JUMP_INFO = {
    (-1, 0): {'start_cols': [1, 2, 4, 5], 'river_rows': [3, 4, 5], 'target_row': 2},
    (1, 0): {'start_cols': [1, 2, 4, 5], 'river_rows': [3, 4, 5], 'target_row': 6},
    (0, -1): {'start_rows': [3, 4, 5], 'river_cols': [1, 2], 'target_col': 0},
    (0, 1): {'start_rows': [3, 4, 5], 'river_cols': [4, 5], 'target_col': 6},
}


INITIAL_FEN = "L.#X#.T/.D.#.C./R.P.W.E/.~~.~~./.~~.~~./.~~.~~./e.w.p.r/.c.#.d./t.#x#.l w - -"
