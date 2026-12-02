"""Score frozen TRAIN/dev O/L inputs and prepare explicit-weight data."""
import argparse
from pathlib import Path
from jungle_nnue.data.search_leaf_labels import run

parser = argparse.ArgumentParser()
parser.add_argument('protocol', type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
result = run(root, args.protocol.resolve())
print({k: result[k] for k in ('passed', 'direct_teacher_calls', 'elapsed_seconds') if k in result})
