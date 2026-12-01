#!/usr/bin/env python3
import argparse
from pathlib import Path
from jungle_nnue.transfer_analysis import verify

parser=argparse.ArgumentParser()
parser.add_argument('--protocol',type=Path,required=True)
args=parser.parse_args()
verify(Path(__file__).resolve().parents[1],args.protocol.resolve())
