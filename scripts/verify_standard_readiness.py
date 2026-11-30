"""Additional saved preparation checks; no teacher calls or optimization."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.data.standard_readiness_verification import verify

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--protocol',type=Path,default=Path('configs/experiments/standard-dataset-labels-v2.json'))
    args=p.parse_args(); print(verify(Path(__file__).resolve().parents[1],args.protocol))
