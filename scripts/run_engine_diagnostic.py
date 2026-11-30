"""Run the committed tactical and paired development-game protocol."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.engine.diagnostic import run

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol',type=Path,default=Path('configs/experiments/rules-search-baseline-v1.json'))
    parser.add_argument('--exports',type=Path,default=Path('artifacts/runs/rules-search-baseline/exports-v1/manifest.json'))
    args=parser.parse_args()
    root=Path.cwd()
    result=run(root,root/args.protocol,root/args.exports)
    print(f"Completed {len(result['games'])} games in {result['total_seconds']:.2f}s; complete={result['complete']}")
