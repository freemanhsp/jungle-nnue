"""Occupied-square relationships under the frozen scoring0 rules."""

from ..captures import DENS, RIVER, can_capture
from ..engine.rules import Position

GEOMETRY_SCHEMA = "jungle-occupied-relationships-v2"


def validate_board(board):
    board = tuple(board)
    Position(board)  # Inventory, terrain and den occupancy; no reachability claim.
    return board


def allowed_square(piece, square):
    return (square != DENS[1 if piece > 0 else -1]
            and (abs(piece) == 1 or square not in RIVER))


def candidate_targets(source, rank):
    x, y = source % 7, source // 7
    targets = set()
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        tx, ty = x + dx, y + dy
        if not (0 <= tx < 7 and 0 <= ty < 9):
            continue
        targets.add(ty * 7 + tx)
        if rank in (6, 7) and source not in RIVER and ty * 7 + tx in RIVER:
            while 0 <= tx < 7 and 0 <= ty < 9 and ty * 7 + tx in RIVER:
                tx, ty = tx + dx, ty + dy
            if 0 <= tx < 7 and 0 <= ty < 9:
                targets.add(ty * 7 + tx)
    return tuple(sorted(targets))


def friendly_occupied_geometry(board, source, target):
    """Ignore the friendly target's rank; never assert an actual recapture."""
    pc, other = board[source], board[target]
    if not pc or not other or pc * other <= 0 or source == target:
        return False
    rank, side = abs(pc), 1 if pc > 0 else -1
    if target == DENS[side] or target not in candidate_targets(source, rank):
        return False
    distance = abs(source % 7 - target % 7) + abs(source // 7 - target // 7)
    if distance > 1:
        step = ((1 if target > source else -1) if source // 7 == target // 7
                else (7 if target > source else -7))
        if any(board[s] for s in range(source + step, target, step)):
            return False
    # Occupied-square attacks differ from walking a rat onto an empty bank.
    if target in RIVER and (rank != 1 or source not in RIVER):
        return False
    if rank == 1 and source in RIVER and target not in RIVER:
        return False
    return True


def relation_key(pc, source, other, target):
    return (0 if pc > 0 else 1, abs(pc), source,
            0 if other > 0 else 1, abs(other), target)


def relationship_edges(board, mode="both"):
    if mode not in ("none", "enemy", "both"):
        raise ValueError("unsupported relationship mode")
    board = validate_board(board)
    if mode == "none":
        return ()
    edges = []
    for source, pc in enumerate(board):
        if not pc:
            continue
        for target in candidate_targets(source, abs(pc)):
            other = board[target]
            if not other:
                continue
            enemy = pc * other < 0 and can_capture(board, source, target)
            friendly = (mode == "both" and pc * other > 0
                        and friendly_occupied_geometry(board, source, target))
            if enemy or friendly:
                edges.append(relation_key(pc, source, other, target))
    return tuple(sorted(edges))
