"""Full-width iterative alpha-beta with per-call, exact-state bounded tables.

Optional bounded den-proximity leaf search. The legacy search stays unchanged.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import time
from typing import Callable

from ..captures import DENS
from .rules import Move, Position, adjudicate, legal_moves, _play_legal
from .search import MATE, SearchResult, _Stop, ordered_moves

ALGORITHM = 'optimized_iterative_alpha_beta_pv_tt_v1'
DEN_ALGORITHM = 'optimized_iterative_alpha_beta_pv_tt_den_v1'


def den_proximity(position: Position) -> bool:
    """Allocation trigger only: an invader is at most two orthogonal steps from a den.

    This deliberately ignores blockers and capture strength; it is not a rule proof.
    """
    return any(piece and abs(square % 7 - DENS[-(1 if piece > 0 else -1)] % 7)
               + abs(square // 7 - DENS[-(1 if piece > 0 else -1)] // 7) <= 2
               for square, piece in enumerate(position.board))


@dataclass(frozen=True)
class _Entry:
    value: float
    bound: str
    pv: tuple[Move, ...]


@dataclass(frozen=True)
class OptimizedResult(SearchResult):
    iterations: tuple[dict, ...]
    beta_cutoffs: int
    tt_probes: int
    tt_hits: int
    tt_cutoffs: int
    tt_entries: int
    hint_entries: int
    max_reached_depth: int
    use_ordering: bool
    tt_capacity: int
    den_extension_plies: int
    extension_triggers: int
    extension_nodes: int
    extension_limit_leaves: int

    def to_dict(self):
        return {**super().to_dict(),
                'algorithm': DEN_ALGORITHM if self.den_extension_plies else ALGORITHM,
                'iterations': list(self.iterations), 'beta_cutoffs': self.beta_cutoffs,
                'tt_probes': self.tt_probes, 'tt_hits': self.tt_hits,
                'tt_cutoffs': self.tt_cutoffs, 'tt_entries': self.tt_entries,
                'hint_entries': self.hint_entries, 'max_reached_depth': self.max_reached_depth,
                'use_ordering': self.use_ordering, 'tt_capacity': self.tt_capacity,
                'den_extension_plies': self.den_extension_plies,
                'extension_triggers': self.extension_triggers,
                'extension_nodes': self.extension_nodes,
                'extension_limit_leaves': self.extension_limit_leaves,
                'pv_plies': len(self.pv)}


def search(position: Position, evaluator: Callable[[Position], float], *, max_depth: int = 64,
           max_nodes: int = 2_000_000, time_limit: float | None = None,
           tt_capacity: int = 50_000, use_ordering: bool = True,
           den_extension_plies: int = 0,
           stop_on_forced_loss: bool = True, cancel: Callable[[], bool] | None = None,
           clock: Callable[[], float] = time.perf_counter) -> OptimizedResult:
    if type(max_depth) is not int or not 1 <= max_depth <= 64:
        raise ValueError('depth must be an integer in 1..64')
    if type(max_nodes) is not int or max_nodes < 1:
        raise ValueError('node budget must be positive')
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError('time limit must be positive and finite')
    if type(tt_capacity) is not int or not 0 <= tt_capacity <= 500_000:
        raise ValueError('table capacity must be an integer in 0..500000')
    if type(use_ordering) is not bool or type(stop_on_forced_loss) is not bool:
        raise ValueError('search switches must be bool')
    if type(den_extension_plies) is not int or not 0 <= den_extension_plies <= 4:
        raise ValueError('den extension must be an integer in 0..4')
    start = clock(); nodes = evaluations = beta_cutoffs = 0
    probes = hits = tt_cutoffs = reached = 0
    triggers = extended_nodes = limit_leaves = 0
    reason = 'max_depth'; iterations = []
    # Local to one root and evaluator. Position includes ply, no_capture and rules.
    # A state's root distance is fixed by its ply, so mate values need no rebasing.
    # Scores are reused only at the SAME remaining depth; deeper entries only order.
    table: OrderedDict[tuple[Position, int, int], _Entry] = OrderedDict()
    hints: OrderedDict[Position, Move] = OrderedDict()
    hint_capacity = max(1, tt_capacity) if tt_capacity else 50_000

    def save(p, depth, extra, value, bound, pv):
        if use_ordering and pv:
            if p not in hints and len(hints) >= hint_capacity:
                hints.popitem(last=False)
            hints[p] = pv[0]
        if not tt_capacity:
            return
        key = (p, depth, extra)
        old = table.get(key)
        if old is not None and old.bound == 'exact' and bound != 'exact':
            return
        if key not in table and len(table) >= tt_capacity:
            table.popitem(last=False)
        table[key] = _Entry(value, bound, pv)

    def ordered(p, moves):
        if not use_ordering:
            return ordered_moves(p, moves)
        hint = hints.get(p)
        return tuple(sorted(moves, key=lambda m: (
            m.target != DENS[-p.side], m != hint,
            -abs(p.board[m.target]), m.source, m.target)))

    def visit(p, depth, extra, alpha, beta, distance):
        nonlocal nodes, evaluations, beta_cutoffs, probes, hits, tt_cutoffs, reason, reached
        nonlocal triggers, extended_nodes, limit_leaves
        if nodes >= max_nodes:
            reason = 'node_budget'; raise _Stop
        if time_limit is not None and clock() - start >= time_limit:
            reason = 'time_budget'; raise _Stop
        if cancel is not None and cancel():
            reason = 'cancelled'; raise _Stop
        nodes += 1; reached = max(reached, distance)
        if extra < den_extension_plies:
            extended_nodes += 1
        if tt_capacity:
            probes += 1
            entry = table.get((p, depth, extra))
            if entry is not None:
                hits += 1
                if (entry.bound == 'exact' or entry.bound == 'lower' and entry.value >= beta
                        or entry.bound == 'upper' and entry.value <= alpha):
                    tt_cutoffs += 1
                    return entry.value, entry.pv
                # Do not tighten the window: keeps fail-soft/PV bound semantics simple.
        moves = legal_moves(p); terminal = adjudicate(p, moves)
        if terminal is not None:
            value = 0. if not terminal.winner else (MATE - distance) * terminal.winner * p.side
            save(p, depth, extra, value, 'exact', ())
            return value, ()
        if depth == 0:
            unstable = bool(den_extension_plies) and den_proximity(p)
            if not unstable or extra == 0:
                limit_leaves += int(unstable)
                evaluations += 1; value = float(evaluator(p))
                if not math.isfinite(value) or not -1. <= value <= 1.:
                    raise ValueError('evaluator must return finite current-player utility in [-1,1]')
                save(p, depth, extra, value, 'exact', ())
                return value, ()
            # No stand pat: all real legal moves compete, including counter-den wins.
            triggers += 1
        alpha_in = alpha; best = -math.inf; pv = ()
        for move in ordered(p, moves):
            child, line = visit(_play_legal(p, move), max(0, depth - 1),
                                extra if depth else extra - 1, -beta, -alpha, distance + 1)
            value = -child
            if value > best:
                best, pv = value, (move, *line)
            alpha = max(alpha, value)
            if alpha >= beta:
                beta_cutoffs += 1; break
        bound = 'upper' if best <= alpha_in else 'lower' if best >= beta else 'exact'
        # Only completed nodes, including sound cutoffs, reach this write.
        save(p, depth, extra, best, bound, pv)
        return best, pv

    def result(move, score, depth, pv):
        return OptimizedResult(move, score, depth, nodes, evaluations, clock() - start, reason, pv,
                               tuple(iterations), beta_cutoffs, probes, hits, tt_cutoffs,
                               len(table), len(hints), reached, use_ordering, tt_capacity,
                               den_extension_plies, triggers, extended_nodes, limit_leaves)

    root_moves = legal_moves(position); outcome = adjudicate(position, root_moves)
    if outcome is not None:
        reason = 'terminal'; nodes = 1
        return result(None, 0. if not outcome.winner else MATE * outcome.winner * position.side, 0, ())
    chosen = ordered_moves(position, root_moves)[0]
    score = None; depth_done = 0; pv = (chosen,)
    for depth in range(1, max_depth + 1):
        before_nodes, before_evaluations, before_time = nodes, evaluations, clock() - start
        before_triggers, before_extended, before_limits = triggers, extended_nodes, limit_leaves
        try:
            value, line = visit(position, depth, den_extension_plies, -math.inf, math.inf, 0)
        except _Stop:
            break
        chosen, score, depth_done, pv = line[0], value, depth, line
        iterations.append({'depth': depth, 'move': chosen.to_list(), 'value': score,
                           'pv': [m.to_list() for m in pv], 'nodes': nodes - before_nodes,
                           'evaluations': evaluations - before_evaluations,
                           'seconds': clock() - start - before_time, 'cumulative_nodes': nodes,
                           'cumulative_seconds': clock() - start, 'pv_plies': len(pv),
                           'extension_triggers': triggers - before_triggers,
                           'extension_nodes': extended_nodes - before_extended,
                           'extension_limit_leaves': limit_leaves - before_limits})
        if value >= MATE - depth - den_extension_plies:
            reason = 'proven_win'; break
        if stop_on_forced_loss and value <= -MATE + depth + den_extension_plies:
            reason = 'proven_loss'; break
    return result(chosen, score, depth_done, pv)
