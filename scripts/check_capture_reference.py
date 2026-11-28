#!/usr/bin/env python3
"""Compare potential captures with the local source-rule C++ subset."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from jungle_nnue.capture_validation import check_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = check_reference(args.dataset, args.output, PROJECT_ROOT)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"capture check failed: {error}\n")
    print(result["rows_including_transforms"], "boards;", result["mismatches"], "mismatches")
    print(args.output / "result.json")


if __name__ == "__main__":
    main()
