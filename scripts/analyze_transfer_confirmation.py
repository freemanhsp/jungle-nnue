#!/usr/bin/env python3
"""Describe saved, already verified transfer confirmation evidence."""
import argparse
from pathlib import Path
from jungle_nnue.transfer_analysis import confirmation_diagnostic

parser = argparse.ArgumentParser()
parser.add_argument('--protocol', type=Path, required=True)
args = parser.parse_args()
confirmation_diagnostic(Path(__file__).resolve().parents[1], args.protocol.resolve())
