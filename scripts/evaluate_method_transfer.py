#!/usr/bin/env python3
import argparse
from pathlib import Path
from jungle_nnue import transfer_evaluation

parser=argparse.ArgumentParser()
parser.add_argument('action',choices=['confirmation','verify_confirmation','probe','matches','verify_matches','tactical','opening_values'])
parser.add_argument('--protocol',type=Path,required=True)
args=parser.parse_args()
getattr(transfer_evaluation,args.action)(Path(__file__).resolve().parents[1],args.protocol.resolve())
