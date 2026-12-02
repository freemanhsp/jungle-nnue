"""Explicit float export with vocabulary, numerical and provenance contracts."""

import hashlib
import json
from pathlib import Path

from .features import FEATURE_SCHEMA, feature_dimensions
from .inference import MODEL_SCHEMA, NUMERICS, TransferCPU
from .vocabulary import vocabulary


def export_document(model, provenance):
    if not isinstance(provenance, dict):
        raise ValueError("explicit transfer provenance required")
    document = {"schema": MODEL_SCHEMA, "feature_schema": FEATURE_SCHEMA,
                "spec": dict(model.spec), "dimensions": feature_dimensions(model.spec),
                "vocabulary_sha256": vocabulary(model.spec["relations"]).sha256,
                "classes": ["win", "loss", "draw"], "numerics": dict(NUMERICS),
                "initialization": "matched-common-P-and-tail;T-zero-v1",
                "weights": {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()},
                "provenance": dict(provenance)}
    TransferCPU(document)
    return document


def export_model(path, model, provenance):
    path = Path(path)
    document = export_document(model, provenance)
    raw = (json.dumps(document, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
