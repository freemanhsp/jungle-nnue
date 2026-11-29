#!/usr/bin/env python3
"""Audit historical train/dev and prepare bounded, isolated hard-label expansion."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from jungle_nnue.data.supervision_study import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=ROOT/"configs/data/supervision-study-v1.json")
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=prepare(ROOT,args.protocol,args.source,args.output)
    print({s:(v["rows"],v["groups"]) for s,v in result["splits"].items()})
