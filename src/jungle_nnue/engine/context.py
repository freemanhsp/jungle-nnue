"""Encode complete state using the original V201 float32 observation semantics."""

import math
import struct

from ..features import RULES
from .rules import Position, adjudicate


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _counter_block(limit: int, count: int) -> list[float]:
    if not limit:
        return [0.0] * 7
    remaining = max(0, limit - count)
    return [1.0] + [_f32(math.exp(-remaining / scale)) for scale in (150., 50., 15., 5., 1.5)] + [float(2 * (remaining % 2) - 1)]


def common_globals(position: Position) -> list[float]:
    return (_counter_block(position.rules.max_plies, position.ply)
            + _counter_block(position.rules.max_no_capture, position.no_capture) + [0., 0., 0.])


def observation(position: Position, *, check_terminal: bool = True) -> dict:
    if check_terminal and adjudicate(position) is not None:
        raise ValueError("terminal state must be evaluated by the adjudicator")
    board = list(position.board) if position.side == 1 else [
        -position.board[(8 - y) * 7 + x] for y in range(9) for x in range(7)]
    return {"schema": "jungle-observation-wld-v1", "board": board, "rules": dict(RULES),
            "history": [[] for _ in range(14)], "common_globals": common_globals(position)}
