"""Deterministic iterative alpha-beta, with only completed iterations published."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable

from ..captures import DENS
from .rules import Move, Position, adjudicate, legal_moves, _play_legal

MATE = 10_000.


@dataclass(frozen=True)
class SearchResult:
    move: Move | None
    value: float | None
    completed_depth: int
    nodes: int
    evaluations: int
    seconds: float
    stop_reason: str
    pv: tuple[Move, ...]

    def to_dict(self) -> dict:
        return {"move": None if self.move is None else self.move.to_list(), "value": self.value,
                "completed_depth": self.completed_depth, "nodes": self.nodes,
                "evaluations": self.evaluations, "seconds": self.seconds, "stop_reason": self.stop_reason,
                "pv": [move.to_list() for move in self.pv]}


class _Stop(Exception):
    pass


def ordered_moves(position: Position, moves: tuple[Move, ...]) -> tuple[Move, ...]:
    # Same ordering for every evaluator; no model-specific policy or leaf extension.
    return tuple(sorted(moves, key=lambda m: (
        -(m.target == DENS[-position.side]), -abs(position.board[m.target]), m.source, m.target)))


def search(position: Position, evaluator: Callable[[Position], float], *, max_depth: int = 3,
           max_nodes: int = 192, time_limit: float | None = None,
           clock: Callable[[], float] = time.perf_counter) -> SearchResult:
    if type(max_depth) is not int or not 1 <= max_depth <= 64:
        raise ValueError("depth must be an integer in 1..64")
    if type(max_nodes) is not int or max_nodes < 1:
        raise ValueError("node budget must be positive")
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("time limit must be positive and finite")
    start = clock()
    root_moves = legal_moves(position)
    outcome = adjudicate(position, root_moves)
    if outcome is not None:
        score = 0. if outcome.winner == 0 else MATE * outcome.winner * position.side
        return SearchResult(None, score, 0, 1, 0, clock()-start, "terminal", ())
    nodes, evaluations = 0, 0
    reason = "max_depth"

    def visit(p: Position, depth: int, alpha: float, beta: float, distance: int):
        nonlocal nodes, evaluations, reason
        if nodes >= max_nodes:
            reason = "node_budget"
            raise _Stop
        if time_limit is not None and clock()-start >= time_limit:
            reason = "time_budget"
            raise _Stop
        nodes += 1
        moves = legal_moves(p)
        terminal = adjudicate(p, moves)
        if terminal is not None:
            value = 0. if not terminal.winner else (MATE-distance)*terminal.winner*p.side
            return value, ()
        if depth == 0:
            evaluations += 1
            value = float(evaluator(p))
            if not math.isfinite(value) or not -1. <= value <= 1.:
                raise ValueError("evaluator must return finite current-player utility in [-1,1]")
            return value, ()
        best, pv = -math.inf, ()
        for move in ordered_moves(p, moves):
            child_value, child_pv = visit(_play_legal(p, move), depth-1, -beta, -alpha, distance+1)
            value = -child_value
            if value > best:
                best, pv = value, (move, *child_pv)
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return best, pv

    chosen = ordered_moves(position, root_moves)[0]
    score, depth_done, line = None, 0, (chosen,)
    for depth in range(1, max_depth+1):
        try:
            value, pv = visit(position, depth, -math.inf, math.inf, 0)
        except _Stop:
            break
        chosen, score, depth_done, line = pv[0], value, depth, pv
        if value >= MATE-depth:
            reason = "proven_win"
            break
    return SearchResult(chosen, score, depth_done, nodes, evaluations, clock()-start, reason, line)
