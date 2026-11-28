"""Versioned F1 piece-square features for current-player observations."""

from __future__ import annotations

from dataclasses import dataclass
import math

FEATURE_SCHEMA = "jungle-f1-piece-square-context-v1"
F2_FEATURE_SCHEMA = "jungle-f2-potential-capture-context-v1"
SHARED_FEATURE_SCHEMA = "jungle-f2-shared-capture-context-v1"
PIECE_FEATURES = 1008
COMMON_GLOBALS = 17
MAX_ACTIVE = 16
RULES = {"scoring": 0, "draw": "draw", "loop": "none"}
FEATURE_LAYOUTS = {FEATURE_SCHEMA: (PIECE_FEATURES, MAX_ACTIVE),
                   F2_FEATURE_SCHEMA: (2 * PIECE_FEATURES, 2 * MAX_ACTIVE),
                   SHARED_FEATURE_SCHEMA: (PIECE_FEATURES + 128, MAX_ACTIVE * 5)}


@dataclass(frozen=True)
class Features:
    piece_ids: tuple[int, ...]
    common_globals: tuple[float, ...]
    threat_ids: tuple[int, ...] = ()
    schema: str = FEATURE_SCHEMA

    @property
    def active_ids(self) -> tuple[int, ...]:
        return self.piece_ids + self.threat_ids


def extract_features(record: dict, schema: str = FEATURE_SCHEMA) -> Features:
    if schema not in FEATURE_LAYOUTS:
        raise ValueError("unsupported feature schema")
    if record.get("schema") != "jungle-observation-wld-v1" or record.get("rules") != RULES:
        raise ValueError("F1 v1 requires the observation v1 NONE/DRAW/scoring0 task")
    history = record["history"]
    if len(history) != 14 or any(history):
        raise ValueError("NONE task requires empty loop history")
    board = record["board"]
    if len(board) != 63:
        raise ValueError("board must contain 63 squares")
    ids = []
    types = set()
    for square, piece in enumerate(board):
        if type(piece) is not int or not -8 <= piece <= 8:
            raise ValueError("piece must be an integer in -8..8")
        if piece == 0:
            continue
        if piece in types:
            raise ValueError("development F1 requires at most one piece of each side/rank")
        types.add(piece)
        side = 0 if piece > 0 else 1
        ids.append((side * 8 + abs(piece) - 1) * 63 + square)
    context = tuple(float(value) for value in record["common_globals"])
    if len(context) != COMMON_GLOBALS or not all(math.isfinite(v) for v in context):
        raise ValueError("common context must contain 17 finite values")
    threat_ids = ()
    if schema in (F2_FEATURE_SCHEMA, SHARED_FEATURE_SCHEMA):
        from .captures import potential_captures
        pairs = potential_captures(board)
        if schema == F2_FEATURE_SCHEMA:
            victims = {target for _, target in pairs}
            threat_ids = tuple(PIECE_FEATURES + (0 if board[square] > 0 else 8) * 63
                               + (abs(board[square]) - 1) * 63 + square
                               for square in sorted(victims))
        else:
            threat_ids = tuple(sorted({PIECE_FEATURES + (0 if board[target] > 0 else 64)
                                      + (abs(board[attacker]) - 1) * 8 + abs(board[target]) - 1
                                      for attacker, target in pairs}))
    return Features(tuple(ids), context, threat_ids, schema)
