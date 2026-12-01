#!/usr/bin/env python3
import argparse
from pathlib import Path
from jungle_nnue.data import transfer_dataset

parser=argparse.ArgumentParser()
parser.add_argument('action',choices=['generate','labels','prepare','verify_labels'])
parser.add_argument('--protocol',type=Path,required=True)
args=parser.parse_args()
getattr(transfer_dataset,args.action)(Path(__file__).resolve().parents[1],args.protocol.resolve())
