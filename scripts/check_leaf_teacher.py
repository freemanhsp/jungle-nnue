"""Run the bounded direct tactical-leaf teacher check."""
import argparse
from pathlib import Path
from jungle_nnue.leaf_teacher_check import run

parser = argparse.ArgumentParser()
parser.add_argument('protocol', type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
result = run(root, args.protocol.resolve())
print({k: result[k] for k in ('passed', 'failed_proved_cases', 'direct_teacher_calls', 'elapsed_seconds')})
