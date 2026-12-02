"""Run the committed metadata-only complete-feature correctness and cost gates."""
import argparse
from pathlib import Path
from jungle_nnue.leaf_transfer_preflight import run

parser = argparse.ArgumentParser()
parser.add_argument('protocol', type=Path)
args = parser.parse_args()
print(run(Path(__file__).resolve().parents[1], args.protocol.resolve()))
