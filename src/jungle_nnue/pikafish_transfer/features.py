"""P1008 plus directed relationships, with shared independently mirrored views."""

from dataclasses import dataclass

from ..features import extract_features
from .geometry import relationship_edges, validate_board
from .vocabulary import PIECE_FEATURES, vocabulary

FEATURE_SCHEMA = "jungle-pikafish-piece-relationships-context-v2"
SPEC_SCHEMA = "jungle-pikafish-complete-spec-v2"
DEFAULT_SPEC = {"hidden": 128, "relations": "both", "mirror": True}
MAX_ACTIVE = 16 + 16 * 15


def validate_spec(spec):
    if (not isinstance(spec, dict) or set(spec) != set(DEFAULT_SPEC)
            or type(spec["hidden"]) is not int or not 2 <= spec["hidden"] <= 8192
            or spec["hidden"] % 2 or spec["relations"] not in ("none", "enemy", "both")
            or type(spec["mirror"]) is not bool):
        raise ValueError("unsupported complete transfer specification")
    return dict(spec)


def reflect_board(board):
    return tuple(board[y * 7 + 6 - x] for y in range(9) for x in range(7))


def opposite_board(board):
    return tuple(-board[(8 - y) * 7 + x] for y in range(9) for x in range(7))


def piece_list(board):
    return tuple(sorted((0 if pc > 0 else 1, abs(pc), square)
                        for square, pc in enumerate(board) if pc))


def canonical_board(board, mirror=True):
    board = validate_board(board)
    reflected = reflect_board(board)
    flipped = mirror and piece_list(reflected) < piece_list(board)
    return (reflected if flipped else board), bool(flipped)


def feature_dimensions(spec):
    spec = validate_spec(spec)
    return PIECE_FEATURES + len(vocabulary(spec["relations"]).keys)


def board_indices(board, spec):
    spec = validate_spec(spec)
    board, mirrored = canonical_board(board, spec["mirror"])
    ids = [((0 if pc > 0 else 8) + abs(pc) - 1) * 63 + square
           for square, pc in enumerate(board) if pc]
    table = vocabulary(spec["relations"])
    ids.extend(PIECE_FEATURES + table.index(k)
               for k in relationship_edges(board, spec["relations"]))
    if len(ids) > MAX_ACTIVE or len(ids) != len(set(ids)):
        raise ValueError("sparse transfer IDs exceed the unique active bound")
    return tuple(sorted(ids)), mirrored


@dataclass(frozen=True)
class TransferFeatures:
    views: tuple
    context: tuple
    mirrored: tuple


def extract(record, spec=None):
    spec = validate_spec(DEFAULT_SPEC if spec is None else spec)
    base = extract_features(record)
    board = validate_board(record["board"])
    first, a = board_indices(board, spec)
    second, b = board_indices(opposite_board(board), spec)
    return TransferFeatures((first, second), base.common_globals, (a, b))


extract_transfer = extract
