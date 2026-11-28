#!/usr/bin/env python3
"""Predict W/L/D JSONL with the independent standard-library CPU evaluator."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from jungle_nnue.inference import CPUModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    try:
        model = CPUModel.load(args.model)
        with args.observations.open(encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                row = json.loads(line)
                print(json.dumps({"row_zero_based": index, "source": row.get("source"),
                                  "predicted_wld": model.predict(row)}, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"inference failed: {error}\n")


if __name__ == "__main__":
    main()
