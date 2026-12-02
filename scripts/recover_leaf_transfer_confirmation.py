"""Recover the JSON summary from completed, frozen saved outputs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.leaf_transfer_recovery import run

parser = argparse.ArgumentParser()
parser.add_argument('--protocol', type=Path, required=True)
args = parser.parse_args()
print(run(Path(__file__).resolve().parents[1], args.protocol))
