"""Generate a bounded, role-isolated ordinary/search-leaf candidate package."""
import argparse
from pathlib import Path
from jungle_nnue.data.search_leaf_sampling import generate

parser = argparse.ArgumentParser()
parser.add_argument('protocol', type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
result = generate(root, args.protocol.resolve())
print(result)
