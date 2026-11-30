"""Audit saved depth-game evidence without new games or training."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.engine.depth_match_verification import verify

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=Path('artifacts/runs/search-depth-matches/v1'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    r = verify(root, root / args.run, root / args.output)
    print(json.dumps({'games': r['games_checked'], 'checks': r['checks'],
                      'max_score_error': r['max_score_error'], 'seconds': r['seconds']}))
