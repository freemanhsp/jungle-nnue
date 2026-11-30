#!/usr/bin/env python3
"""Prepare paired search/outcome labels and bounded isolated E."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jungle_nnue.data.paired_supervision import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/data/paired-supervision-v1.json")
    args = parser.parse_args()
    prepare(ROOT, args.protocol)
