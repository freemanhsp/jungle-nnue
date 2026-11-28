"""Potential capture geometry for KataGomo scoring=0, without game history."""

from __future__ import annotations

CAPTURE_SCHEMA = "katagomo-scoring0-potential-capture-v1"
RIVER = frozenset(y * 7 + x for y in (3, 4, 5) for x in (1, 2, 4, 5))
TRAPS = {1: frozenset((52, 58, 60)), -1: frozenset((10, 2, 4))}
DENS = {1: 59, -1: 3}


def can_capture(board: list[int], source: int, target: int) -> bool:
    """Test an occupied enemy destination on an already validated 63-square board."""
    attacker, victim = board[source], board[target]
    if not attacker or not victim or attacker * victim >= 0:
        return False
    side = 1 if attacker > 0 else -1
    rank, victim_rank = abs(attacker), abs(victim)
    if target == DENS[side]:
        return False
    x0, y0 = source % 7, source // 7
    x1, y1 = target % 7, target // 7
    dx, dy = x1 - x0, y1 - y0
    if dx and dy:
        return False
    distance = abs(dx) + abs(dy)
    if distance != 1:
        if rank not in (6, 7) or distance not in (3, 4) or source in RIVER or target in RIVER:
            return False
        step = (1 if dx > 0 else -1) if dx else (7 if dy > 0 else -7)
        intermediate = range(source + step, target, step)
        if any(square not in RIVER or board[square] for square in intermediate):
            return False
    if target in RIVER:
        if rank != 1 or source not in RIVER:
            return False
    if rank == 1 and source in RIVER and target not in RIVER:
        return False
    # Source scoring=0 checks the target's trap before elephant/rat exceptions.
    if target in TRAPS[side]:
        return True
    if rank == 1 and victim_rank == 8:
        return True
    return rank >= victim_rank and not (rank == 8 and victim_rank == 1)


def potential_captures(board: list[int]) -> tuple[tuple[int, int], ...]:
    """Ordered (attacker square, victim square) pairs, for both hypothetical sides."""
    occupied = [index for index, piece in enumerate(board) if piece]
    return tuple((source, target) for source in occupied for target in occupied
                 if can_capture(board, source, target))
