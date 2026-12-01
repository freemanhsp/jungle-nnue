#!/usr/bin/env python3
"""Run a committed train/dev-only transfer protocol."""
import argparse
from pathlib import Path
from jungle_nnue.method_transfer import run

parser=argparse.ArgumentParser()
parser.add_argument('--protocol',type=Path,required=True)
args=parser.parse_args()
run(Path(__file__).resolve().parents[1],args.protocol.resolve())
