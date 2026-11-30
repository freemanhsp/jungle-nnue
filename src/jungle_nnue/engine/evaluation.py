"""Fixed hand evaluator and portable, provenance-bound frozen NNUE values."""

import hashlib
import json
import math
from pathlib import Path

from ..captures import DENS, TRAPS
from ..features import FEATURE_SCHEMA
from ..inference import CPUModel
from .context import observation
from .rules import Position

EVALUATOR_SCHEMA = "jungle-engine-evaluator-v1"
HANDCRAFTED_SCHEMA = "jungle-handcrafted-rank-distance-v1"


def handcrafted(position: Position) -> float:
    """Fixed rank*100 plus ten points per den-distance step; enemy trap penalty35."""
    absolute = 0.
    for square, piece in enumerate(position.board):
        if not piece:
            continue
        side = 1 if piece > 0 else -1
        den = DENS[-side]
        distance = abs(square%7-den%7)+abs(square//7-den//7)
        value = abs(piece)*100 + 10*(11-distance) - (35 if square in TRAPS[-side] else 0)
        absolute += side*value
    return math.tanh(position.side*absolute/1500.)


class FrozenEvaluator:
    def __init__(self, document: dict):
        if (document.get('schema') != EVALUATOR_SCHEMA or document.get('condition') not in
                ('f1-h64-hard','f1-h64-soft','presence-h64-soft') or document.get('seed') != 1729):
            raise ValueError("unsupported frozen engine evaluator")
        if document['model'].get('feature_schema') != FEATURE_SCHEMA:
            raise ValueError("this route requires F1-compatible sparse features")
        self.document = document
        self.model = CPUModel(document['model'])

    @classmethod
    def load(cls, path: Path, expected_sha256: str | None = None):
        data = path.read_bytes()
        if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError("export hash changed")
        return cls(json.loads(data))

    def probabilities(self, position: Position) -> tuple[float, float, float]:
        # Search is responsible for terminal detection before every leaf call.
        return self.model.predict(observation(position, check_terminal=False))

    def __call__(self, position: Position) -> float:
        win, loss, _ = self.probabilities(position)
        return win-loss
