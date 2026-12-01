"""Probe, play or verify the frozen standard-feature common-search protocol."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from jungle_nnue.standard_matches import probe,run,verify

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["probe","run","verify"]);p.add_argument("--protocol",type=Path,default=Path("configs/experiments/standard-matches-v1.json"))
    args=p.parse_args();args.protocol=args.protocol.resolve();root=Path(__file__).resolve().parents[1];r={"probe":probe,"run":run,"verify":verify}[args.action](root,args.protocol)
    print(json.dumps({k:v for k,v in r.items() if k not in ("games","search_rows")},ensure_ascii=False))
