"""Independent Jungle adaptation of conditional positions and typed spatial relations."""

from dataclasses import dataclass
from functools import lru_cache

from .accumulators import flip_board, piece_id
from .captures import DENS, RIVER, can_capture, potential_captures
from .features import extract_features

FEATURE_VERSION = "jungle-pikafish-features-v1"
DEFAULT_FEATURES = {"relations": "none", "position_buckets": False, "mirror": False}


def validate_features(spec: dict):
    if (set(spec) != set(DEFAULT_FEATURES) or spec["relations"] not in ("none", "shared", "enemy", "both")
            or type(spec["position_buckets"]) is not bool or type(spec["mirror"]) is not bool):
        raise ValueError("unsupported adapted feature specification")


def reflect_board(board) -> tuple[int, ...]:
    return tuple(board[y * 7 + 6 - x] for y in range(9) for x in range(7))


def canonical_board(board, mirror: bool) -> tuple[int, ...]:
    direct = tuple(board)
    return min(direct, reflect_board(direct)) if mirror else direct


def material_bucket(board) -> int:
    """Four own-side states: rat presence * 2 + tiger/lion presence."""
    return 2 * int(1 in board) + int(6 in board or 7 in board)


def candidate_targets(square: int, rank: int) -> tuple[int, ...]:
    x, y = square % 7, square // 7
    targets = set()
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, ny = x + dx, y + dy
        if 0 <= nx < 7 and 0 <= ny < 9:
            targets.add(ny * 7 + nx)
            if rank in (6, 7) and square not in RIVER and ny * 7 + nx in RIVER:
                while 0 <= nx < 7 and 0 <= ny < 9 and ny * 7 + nx in RIVER:
                    nx, ny = nx + dx, ny + dy
                if 0 <= nx < 7 and 0 <= ny < 9:
                    targets.add(ny * 7 + nx)
    return tuple(sorted(targets))


def covers_friend(board, source: int, target: int) -> bool:
    """Friendly occupied-square attack geometry, ignoring rank; no recapture claim."""
    pc, other = board[source], board[target]
    if not pc or not other or pc * other <= 0 or source == target:
        return False
    side, rank = (1 if pc > 0 else -1), abs(pc)
    if target == DENS[side] or target not in candidate_targets(source, rank):
        return False
    distance = abs(source % 7 - target % 7) + abs(source // 7 - target // 7)
    if distance > 1:
        step = (1 if target > source else -1) if source // 7 == target // 7 else (7 if target > source else -7)
        if any(board[s] for s in range(source + step, target, step)):
            return False
    if target in RIVER and (rank != 1 or source not in RIVER):
        return False
    if rank == 1 and source in RIVER and target not in RIVER:
        return False
    return True


@lru_cache(maxsize=1)
def relation_tables() -> tuple:
    """Enumerate only possible geometric typed pairs; tables never depend on data."""
    enemy, friendly = [], []
    pieces = tuple(range(-8, 0)) + tuple(range(1, 9))
    board = [0] * 63
    for pc in pieces:
        for source in range(63):
            board[source] = pc
            for target in candidate_targets(source, abs(pc)):
                for other in pieces:
                    # One piece per side/rank in the observation task.
                    if other == pc:
                        continue
                    board[target] = other
                    key = (pc, source, target, other)
                    if pc * other < 0 and can_capture(board, source, target):
                        enemy.append(key)
                    elif pc * other > 0 and covers_friend(board, source, target):
                        friendly.append(key)
                board[target] = 0
            board[source] = 0
    enemy, friendly = tuple(sorted(enemy)), tuple(sorted(friendly))
    return enemy, friendly, {v: i for i, v in enumerate(enemy)}, {v: i for i, v in enumerate(friendly)}


def feature_dimensions(spec: dict) -> int:
    validate_features(spec)
    positions = 4032 if spec["position_buckets"] else 1008
    mode = spec["relations"]
    if mode == "none":
        return positions
    if mode == "shared":
        return positions + 128
    enemy, friendly, _, _ = relation_tables()
    return positions + len(enemy) + (len(friendly) if mode == "both" else 0)


def board_indices(board, spec: dict) -> tuple[int, ...]:
    board = canonical_board(board, spec["mirror"])
    positions = 4032 if spec["position_buckets"] else 1008
    offset = 1008 * material_bucket(board) if spec["position_buckets"] else 0
    ids = [offset + piece_id(s, p) for s, p in enumerate(board) if p]
    mode = spec["relations"]
    if mode == "shared":
        ids.extend(sorted({positions + (0 if board[t] > 0 else 64) + (abs(board[s]) - 1) * 8 + abs(board[t]) - 1
                           for s, t in potential_captures(board)}))
    elif mode in ("enemy", "both"):
        enemy, _, enemy_map, friend_map = relation_tables()
        extra = []
        for source, pc in enumerate(board):
            if not pc:
                continue
            for target in candidate_targets(source, abs(pc)):
                other = board[target]
                if not other:
                    continue
                key = (pc, source, target, other)
                if pc * other < 0 and can_capture(board, source, target):
                    extra.append(positions + enemy_map[key])
                elif mode == "both" and pc * other > 0 and covers_friend(board, source, target):
                    extra.append(positions + len(enemy) + friend_map[key])
        ids.extend(sorted(extra))
    if len(ids) > 80 or len(ids) != len(set(ids)):
        raise ValueError("adapted sparse indices exceed the unique 80-item bound")
    return tuple(ids)


@dataclass(frozen=True)
class AdaptedInput:
    views: tuple[tuple[int, ...], ...]
    context: tuple[float, ...]
    head: int


def extract_adapted(record: dict, spec: dict, views: int, heads: int = 1) -> AdaptedInput:
    validate_features(spec)
    if views not in (1, 2) or heads not in (1, 16):
        raise ValueError("unsupported perspective or material head count")
    base = extract_features(record)
    board = tuple(record["board"])
    opposing = flip_board(board)
    selected = (board,) if views == 1 else (board, opposing)
    head = material_bucket(board) * 4 + material_bucket(opposing) if heads == 16 else 0
    return AdaptedInput(tuple(board_indices(b, spec) for b in selected), base.common_globals, head)
