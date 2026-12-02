"""运行或独立核验已提交的一次冻结确认。更新日期：2026-12-03。"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jungle_nnue.leaf_transfer_confirmation import run, verify

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print((verify if arguments.verify else run)(root, arguments.protocol))
