"""Verify and export the protocol's three frozen models; no optimization."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.engine.export import export_frozen

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol',type=Path,default=Path('configs/experiments/rules-search-baseline-v1.json'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=Path.cwd()
    report=export_frozen(root,json.loads(args.protocol.read_text()),root/args.output)
    (root/args.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))
