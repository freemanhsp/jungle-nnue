"""Training command prepared for user review. Do not run during readiness work."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.standard_training import run

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--protocol',type=Path,default=Path('configs/experiments/standard-training-proposal-v1.json'))
    args=p.parse_args(); print(run(Path(__file__).resolve().parents[1],args.protocol))
