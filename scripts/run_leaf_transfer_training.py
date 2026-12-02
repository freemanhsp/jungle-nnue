"""Run or verify the committed, bounded search-leaf/feature training protocol."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jungle_nnue.leaf_transfer_training import run, verify

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print((verify if arguments.verify else run)(root, arguments.protocol))
