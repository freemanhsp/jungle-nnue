#!/usr/bin/env python3
"""Evaluate a committed holdout protocol using standard-library CPU inference."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from jungle_nnue.holdout import run_holdout, verify_frozen_sources

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("--screening",required=True,type=Path)
    parser.add_argument("--protocol",type=Path,default=ROOT/"configs/experiments/shared-relations-holdout-v1.json")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    try:
        if args.check_only:
            verify_frozen_sources(args.dataset,args.screening,args.protocol,ROOT)
            print("Committed protocol, source data and nine selected weights match; test file not opened.")
        else:
            if args.output is None:
                parser.error("--output is required for evaluation")
            run_holdout(args.dataset,args.screening,args.protocol,args.output,ROOT)
            print(args.output/"result.json")
    except (ValueError,KeyError,OSError) as error:
        parser.exit(1,f"holdout evaluation failed: {error}\n")

if __name__=="__main__":
    main()
