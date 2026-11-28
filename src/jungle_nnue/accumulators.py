"""Float sparse accumulators for observed board transitions, without game rules."""

from dataclasses import dataclass
import math

from .captures import potential_captures
from .features import FEATURE_SCHEMA, F2_FEATURE_SCHEMA, SHARED_FEATURE_SCHEMA, PIECE_FEATURES, extract_features
from .inference import CPUModel


def flip_board(board) -> tuple[int, ...]:
    """Change player perspective: reverse ranks, preserve files, negate pieces."""
    return tuple(-board[(8-y)*7+x] for y in range(9) for x in range(7))


def piece_id(square: int, piece: int) -> int:
    return ((0 if piece > 0 else 8) + abs(piece)-1)*63 + square


def flip_id(index: int, schema: str) -> int:
    if index >= PIECE_FEATURES and schema == SHARED_FEATURE_SCHEMA:
        return PIECE_FEATURES + ((index-PIECE_FEATURES) ^ 64)
    offset = PIECE_FEATURES if index >= PIECE_FEATURES else 0
    slot, square = divmod(index-offset, 63)
    return offset + (slot ^ 8)*63 + (8-square//7)*7 + square%7


def extra_ids(board, schema: str) -> tuple[int, ...]:
    if schema == FEATURE_SCHEMA:
        return ()
    pairs = potential_captures(board)
    if schema == F2_FEATURE_SCHEMA:
        return tuple(PIECE_FEATURES + piece_id(target, board[target])
                     for target in sorted({target for _, target in pairs}))
    if schema == SHARED_FEATURE_SCHEMA:
        return tuple(sorted({PIECE_FEATURES + (0 if board[target] > 0 else 64)
                             + (abs(board[attacker])-1)*8 + abs(board[target])-1
                             for attacker, target in pairs}))
    raise ValueError("unsupported accumulator schema")


def full_sum(model: CPUModel, indices) -> tuple[float, ...]:
    values = model.hidden_bias.copy()
    for index in indices:
        for unit, value in enumerate(model.pieces[index]):
            values[unit] += value
    return tuple(values)


def difference_sum(model: CPUModel, old, removed, added) -> tuple[float, ...]:
    values = list(old)
    for indices, sign in ((removed, -1), (added, 1)):
        for index in indices:
            for unit, value in enumerate(model.pieces[index]):
                values[unit] += sign*value
    return tuple(values)


def finish(model: CPUModel, accumulation, context) -> tuple[float, float, float]:
    hidden = [min(1.0, max(0.0, a + sum(w*v for w, v in zip(row, context))))
              for a, row in zip(accumulation, model.context)]
    logits = [bias + sum(w*v for w, v in zip(row, hidden))
              for bias, row in zip(model.output_bias, model.output)]
    exponents = [math.exp(value-max(logits)) for value in logits]
    total = sum(exponents)
    return tuple(value/total for value in exponents)


@dataclass(frozen=True)
class Frame:
    board: tuple[int, ...]
    perspective: int
    context: tuple[float, ...]
    indices: tuple[tuple[int, ...], ...]
    accumulations: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class Update:
    weight_rows: int
    piece_rows: int
    relation_rows: int


class AccumulatorStack:
    def __init__(self, model: CPUModel):
        self.model = model
        self.frames: list[Frame] = []

    @property
    def frame(self) -> Frame:
        if not self.frames:
            raise ValueError("reset the accumulator before prediction or update")
        return self.frames[-1]

    def predict(self) -> tuple[float, float, float]:
        frame = self.frame
        return finish(self.model, frame.accumulations[frame.perspective], frame.context)

    def pop(self) -> Frame:
        if len(self.frames) < 2:
            raise ValueError("cannot undo the initial accumulator")
        self.frames.pop()
        return self.frame


class SingleViewAccumulator(AccumulatorStack):
    def reset(self, record: dict):
        f = extract_features(record, self.model.feature_schema)
        frame = Frame(tuple(record["board"]), 0, f.common_globals, (f.active_ids,),
                      (full_sum(self.model, f.active_ids),))
        self.frames = [frame]

    def push(self, record: dict) -> Update:
        old = self.frame
        f = extract_features(record, self.model.feature_schema)
        removed = tuple(sorted(set(old.indices[0])-set(f.active_ids)))
        added = tuple(sorted(set(f.active_ids)-set(old.indices[0])))
        values = difference_sum(self.model, old.accumulations[0], removed, added)
        self.frames.append(Frame(tuple(record["board"]), 0, f.common_globals, (f.active_ids,), (values,)))
        changes = removed+added
        pieces = sum(index < PIECE_FEATURES for index in changes)
        return Update(len(changes), pieces, len(changes)-pieces)


class DualViewAccumulator(AccumulatorStack):
    """Two fixed sparse perspectives; only the current one enters the old model."""
    def __init__(self, model: CPUModel, *, incremental: bool = True):
        super().__init__(model)
        self.incremental = incremental

    def _inputs(self, record: dict, perspective: int) -> tuple:
        f = extract_features(record, FEATURE_SCHEMA)  # validate once, without extra geometry
        board = flip_board(record["board"]) if perspective else tuple(record["board"])
        pieces = tuple(sorted(flip_id(i, FEATURE_SCHEMA) for i in f.piece_ids)) if perspective else f.piece_ids
        extras = extra_ids(board, self.model.feature_schema)
        first = pieces+extras
        second = tuple(flip_id(i, self.model.feature_schema) for i in first)
        return board, f.common_globals, (first, second)

    def reset(self, record: dict):
        board, context, indices = self._inputs(record, 0)
        self.frames = [Frame(board, 0, context, indices,
                             tuple(full_sum(self.model, ids) for ids in indices))]

    def push(self, record: dict) -> Update:
        old = self.frame
        perspective = 1-old.perspective
        board, context, indices = self._inputs(record, perspective)
        if not self.incremental:
            values = tuple(full_sum(self.model, ids) for ids in indices)
            pieces = sum(i < PIECE_FEATURES for ids in indices for i in ids)
            count = sum(len(ids) for ids in indices)
        else:
            removed, added = [], []
            for square, (before, after) in enumerate(zip(old.board, board)):
                if before != after:
                    if before:
                        removed.append(piece_id(square, before))
                    if after:
                        added.append(piece_id(square, after))
            pieces = 2*(len(removed)+len(added))
            previous_extra = {i for i in old.indices[0] if i >= PIECE_FEATURES}
            next_extra = {i for i in indices[0] if i >= PIECE_FEATURES}
            removed.extend(sorted(previous_extra-next_extra))
            added.extend(sorted(next_extra-previous_extra))
            schema = self.model.feature_schema
            values = (difference_sum(self.model, old.accumulations[0], removed, added),
                      difference_sum(self.model, old.accumulations[1],
                                     tuple(flip_id(i, schema) for i in removed),
                                     tuple(flip_id(i, schema) for i in added)))
            count = 2*(len(removed)+len(added))
        self.frames.append(Frame(board, perspective, context, indices, values))
        return Update(count, pieces, count-pieces)
