"""Static typed vocabulary; independent of samples, labels and frequencies."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from types import MappingProxyType

from ..captures import can_capture
from .geometry import (GEOMETRY_SCHEMA, allowed_square, candidate_targets,
                       friendly_occupied_geometry, relation_key)

VOCABULARY_SCHEMA = "jungle-pikafish-relationships-static-v2"
PIECE_FEATURES = 1008


@dataclass(frozen=True)
class Vocabulary:
    mode: str
    keys: tuple
    indices: object
    sha256: str
    enemy_count: int
    friendly_count: int

    def index(self, key):
        try:
            return self.indices[key]
        except KeyError as error:
            raise ValueError("activated relationship is missing from static vocabulary") from error


@lru_cache(maxsize=3)
def vocabulary(mode="both"):
    if mode not in ("none", "enemy", "both"):
        raise ValueError("unsupported relationship mode")
    keys = []
    if mode != "none":
        pieces = tuple(range(-8, 0)) + tuple(range(1, 9))
        board = [0] * 63
        for pc in pieces:
            for source in range(63):
                if not allowed_square(pc, source):
                    continue
                board[source] = pc
                for target in candidate_targets(source, abs(pc)):
                    for other in pieces:
                        if other == pc or not allowed_square(other, target):
                            continue
                        board[target] = other
                        enemy = pc * other < 0 and can_capture(board, source, target)
                        friendly = (mode == "both" and pc * other > 0
                                    and friendly_occupied_geometry(board, source, target))
                        if enemy or friendly:
                            keys.append(relation_key(pc, source, other, target))
                    board[target] = 0
                board[source] = 0
    keys = tuple(sorted(keys))
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate static relationship key")
    payload = {"schema": VOCABULARY_SCHEMA, "geometry": GEOMETRY_SCHEMA,
               "mode": mode, "keys": keys}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    enemy_count = sum(k[0] != k[3] for k in keys)
    return Vocabulary(mode, keys, MappingProxyType({k: i for i, k in enumerate(keys)}),
                      hashlib.sha256(raw).hexdigest(), enemy_count, len(keys) - enemy_count)
