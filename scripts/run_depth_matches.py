"""Run committed 2x2 depth games with no shallow fallback for deep players."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.engine.depth_match import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, default=Path('configs/experiments/search-depth-matches-v1.json'))
    args = parser.parse_args()
    root = Path.cwd()
    result = run(root, root / args.protocol)
    print(f"Complete={result['complete']}; new games={result['new_games']}; "
          f"nodes={result['new_nodes']}; matches={result['match_seconds']:.2f}s")
