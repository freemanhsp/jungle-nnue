"""Snapshot undo and strict, self-contained replay logs."""

from __future__ import annotations

import hashlib
import json

from .rules import Move, Position, adjudicate, play

GAME_SCHEMA = "jungle-game-v1"


def position_hash(position: Position) -> str:
    payload = json.dumps(position.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Game:
    def __init__(self, initial: Position):
        self.positions = [initial]
        self.moves: list[Move] = []

    @property
    def position(self) -> Position:
        return self.positions[-1]

    def push(self, move: Move) -> Position:
        position = play(self.position, move)
        self.moves.append(move)
        self.positions.append(position)
        return position

    def pop(self) -> Position:
        if not self.moves:
            raise ValueError("cannot undo the initial state")
        self.moves.pop()
        self.positions.pop()
        return self.position

    def to_dict(self) -> dict:
        outcome = adjudicate(self.position)
        return {"schema": GAME_SCHEMA, "initial": self.positions[0].to_dict(),
                "moves": [{"move": move.to_list(), "position_sha256": position_hash(position)}
                          for move, position in zip(self.moves, self.positions[1:])],
                "final": self.position.to_dict(),
                "result": None if outcome is None else outcome.to_dict()}

    @classmethod
    def replay(cls, record: dict) -> Game:
        if set(record) != {"schema", "initial", "moves", "final", "result"} or record["schema"] != GAME_SCHEMA:
            raise ValueError("unsupported game log")
        game = cls(Position.from_dict(record["initial"]))
        for row in record["moves"]:
            if set(row) != {"move", "position_sha256"} or type(row["move"]) is not list or len(row["move"]) != 2:
                raise ValueError("invalid move record")
            game.push(Move(*row["move"]))
            if position_hash(game.position) != row["position_sha256"]:
                raise ValueError("position hash differs during replay")
        if game.to_dict() != record:
            raise ValueError("final state or result differs during replay")
        return game
