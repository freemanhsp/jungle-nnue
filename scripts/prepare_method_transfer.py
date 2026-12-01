#!/usr/bin/env python3
import argparse
from pathlib import Path
from jungle_nnue import transfer_plan

parser=argparse.ArgumentParser();parser.add_argument('action',choices=['training','freeze']);args=parser.parse_args()
print(getattr(transfer_plan,args.action)(Path(__file__).resolve().parents[1]))
