"""Independent complete-turn rules for the frozen scoring0/DRAW/NONE profile."""

from __future__ import annotations

from dataclasses import dataclass

from ..captures import DENS, RIVER, can_capture

RULE_SCHEMA = "jungle-scoring0-draw-none-v1"
POSITION_SCHEMA = "jungle-position-v1"


@dataclass(frozen=True)
class Rules:
    max_plies: int = 400
    max_no_capture: int = 200

    def __post_init__(self):
        for value in (self.max_plies, self.max_no_capture):
            if type(value) is not int or value < 0:
                raise ValueError("limits must be nonnegative integers")

    def to_dict(self) -> dict:
        return {"schema": RULE_SCHEMA, "max_plies": self.max_plies,
                "max_no_capture": self.max_no_capture}

    @classmethod
    def from_dict(cls, record: dict) -> Rules:
        if set(record) != {"schema", "max_plies", "max_no_capture"} or record["schema"] != RULE_SCHEMA:
            raise ValueError("unsupported rules")
        return cls(record["max_plies"], record["max_no_capture"])


@dataclass(frozen=True, order=True)
class Move:
    source: int
    target: int

    def __post_init__(self):
        if any(type(v) is not int or not 0 <= v < 63 for v in (self.source, self.target)):
            raise ValueError("move squares must be integers in 0..62")

    def to_list(self) -> list[int]:
        return [self.source, self.target]


@dataclass(frozen=True)
class Position:
    board: tuple[int, ...]
    side: int = 1
    ply: int = 0
    no_capture: int = 0
    rules: Rules = Rules()

    def __post_init__(self):
        if type(self.board) is not tuple or len(self.board) != 63:
            raise ValueError("board must be an immutable 63-square tuple")
        if type(self.side) is not int or self.side not in (-1, 1) or not isinstance(self.rules, Rules):
            raise ValueError("invalid side or rules")
        if any(type(v) is not int or v < 0 for v in (self.ply, self.no_capture)) or self.no_capture > self.ply:
            raise ValueError("invalid complete-turn counters")
        pieces = set()
        for square, piece in enumerate(self.board):
            if type(piece) is not int or not -8 <= piece <= 8:
                raise ValueError("invalid piece")
            if not piece:
                continue
            if piece in pieces or (square in RIVER and abs(piece) != 1):
                raise ValueError("duplicate inventory or non-rat in river")
            pieces.add(piece)
            if square == DENS[1 if piece > 0 else -1]:
                raise ValueError("piece in own den")
        if self.board[DENS[1]] < 0 and self.board[DENS[-1]] > 0:
            raise ValueError("both dens occupied by invaders")

    def to_dict(self) -> dict:
        return {"schema": POSITION_SCHEMA, "board": list(self.board), "side": self.side,
                "ply": self.ply, "no_capture": self.no_capture, "rules": self.rules.to_dict()}

    @classmethod
    def from_dict(cls, record: dict) -> Position:
        if set(record) != {"schema", "board", "side", "ply", "no_capture", "rules"}:
            raise ValueError("incomplete or unknown position fields")
        if record["schema"] != POSITION_SCHEMA or type(record["board"]) is not list:
            raise ValueError("unsupported position")
        return cls(tuple(record["board"]), record["side"], record["ply"], record["no_capture"],
                   Rules.from_dict(record["rules"]))


@dataclass(frozen=True)
class Outcome:
    winner: int
    reason: str

    def to_dict(self) -> dict:
        return {"winner": self.winner, "reason": self.reason}


def initial_position(rules: Rules = Rules()) -> Position:
    board = [0] * 63
    white = {0: 7, 6: 6, 8: 3, 12: 2, 14: 1, 16: 5, 18: 4, 20: 8}
    for square, rank in white.items():
        board[square] = -rank
        board[62 - square] = rank
    return Position(tuple(board), rules=rules)


def _fixed_outcome(position: Position) -> Outcome | None:
    board, rules = position.board, position.rules
    if board[DENS[-1]] > 0:
        return Outcome(1, "den")
    if board[DENS[1]] < 0:
        return Outcome(-1, "den")
    if rules.max_plies and position.ply >= rules.max_plies:
        return Outcome(0, "max_plies")
    if rules.max_no_capture and position.no_capture >= rules.max_no_capture:
        return Outcome(0, "no_capture")
    return None


def raw_moves(position: Position) -> tuple[Move, ...]:
    """Geometric moves, for adjudication/oracles; does not bypass public terminal checks."""
    board, side = position.board, position.side
    result = []
    for source, piece in enumerate(board):
        if piece * side <= 0:
            continue
        x, y = source % 7, source // 7
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            tx, ty = x + dx, y + dy
            if not (0 <= tx < 7 and 0 <= ty < 9):
                continue
            target = ty * 7 + tx
            if abs(piece) in (6, 7) and target in RIVER:
                blocked = False
                while target in RIVER:
                    if board[target]:
                        blocked = True
                        break
                    tx, ty = tx + dx, ty + dy
                    target = ty * 7 + tx
                if blocked:
                    continue
            if target == DENS[side] or board[target] * side > 0:
                continue
            if target in RIVER and abs(piece) != 1:
                continue
            if board[target] and not can_capture(board, source, target):
                continue
            result.append(Move(source, target))
    return tuple(sorted(result))


def legal_moves(position: Position) -> tuple[Move, ...]:
    return () if _fixed_outcome(position) is not None else raw_moves(position)


def adjudicate(position: Position, moves: tuple[Move, ...] | None = None) -> Outcome | None:
    result = _fixed_outcome(position)
    if result is not None:
        return result
    if not (raw_moves(position) if moves is None else moves):
        return Outcome(-position.side, "no_moves")
    return None


def _play_legal(position: Position, move: Move) -> Position:
    """Internal fast path: caller has generated the move on a nonterminal position."""
    board = list(position.board)
    captured = bool(board[move.target])
    board[move.target], board[move.source] = board[move.source], 0
    return Position(tuple(board), -position.side, position.ply + 1,
                    0 if captured else position.no_capture + 1, position.rules)


def play(position: Position, move: Move) -> Position:
    if move not in legal_moves(position):
        raise ValueError("illegal move or finished game")
    return _play_legal(position, move)
