"""Independent standard-library CPU evaluation of exported F1 weights."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .features import COMMON_GLOBALS, FEATURE_LAYOUTS, FEATURE_SCHEMA, F2_FEATURE_SCHEMA, SHARED_FEATURE_SCHEMA, RULES, extract_features

MODEL_SCHEMA = "jungle-f1-float-json-v1"
MODEL_SCHEMAS = {FEATURE_SCHEMA: MODEL_SCHEMA, F2_FEATURE_SCHEMA: "jungle-f2-float-json-v1",
                 SHARED_FEATURE_SCHEMA: "jungle-f2-shared-float-json-v1"}


class CPUModel:
    def __init__(self, document: dict):
        self.feature_schema = document.get("feature_schema")
        if (self.feature_schema not in MODEL_SCHEMAS
                or document.get("schema") != MODEL_SCHEMAS[self.feature_schema]
                or document.get("rules") != RULES
                or document.get("classes") != ["win", "loss", "draw"]
                or document.get("activation") != "clip_0_1"
                or document.get("source_dtype") != "float32"):
            raise ValueError("unsupported model semantics")
        self.hidden = document["hidden"]
        if type(self.hidden) is not int or not 1 <= self.hidden <= 4096:
            raise ValueError("invalid hidden width")
        weights = document["weights"]
        self.pieces = weights["pieces"]
        self.context = weights["context"]
        self.hidden_bias = weights["hidden_bias"]
        self.output = weights["output"]
        self.output_bias = weights["output_bias"]
        count, _ = FEATURE_LAYOUTS[self.feature_schema]
        self._matrix(self.pieces, count, self.hidden)
        self._matrix(self.context, self.hidden, COMMON_GLOBALS)
        self._vector(self.hidden_bias, self.hidden)
        self._matrix(self.output, 3, self.hidden)
        self._vector(self.output_bias, 3)

    @staticmethod
    def _vector(values: list, size: int):
        if len(values) != size or not all(type(v) in (int, float) and math.isfinite(v) for v in values):
            raise ValueError("invalid weight dimensions or nonfinite weights")

    @classmethod
    def _matrix(cls, values: list, rows: int, columns: int):
        if len(values) != rows:
            raise ValueError("invalid weight dimensions")
        for row in values:
            cls._vector(row, columns)

    @classmethod
    def load(cls, path: Path) -> CPUModel:
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def predict(self, record: dict) -> tuple[float, float, float]:
        features = extract_features(record, self.feature_schema)
        hidden = self.hidden_bias.copy()
        for index in features.active_ids:
            row = self.pieces[index]
            for unit in range(self.hidden):
                hidden[unit] += row[unit]
        for unit in range(self.hidden):
            hidden[unit] += sum(w * value for w, value in zip(self.context[unit], features.common_globals))
            hidden[unit] = min(1.0, max(0.0, hidden[unit]))
        logits = [bias + sum(w * value for w, value in zip(row, hidden))
                  for bias, row in zip(self.output_bias, self.output)]
        maximum = max(logits)
        exponents = [math.exp(value - maximum) for value in logits]
        denominator = sum(exponents)
        return tuple(value / denominator for value in exponents)
