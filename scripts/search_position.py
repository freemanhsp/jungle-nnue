"""Choose a legal move on a complete state with the shared search baseline."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.engine.evaluation import FrozenEvaluator, handcrafted
from jungle_nnue.engine.rules import Position, initial_position
from jungle_nnue.engine.search import search

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--position',type=Path,help='complete jungle-position-v1 JSON; default standard opening')
    parser.add_argument('--model',type=Path,help='portable frozen evaluator; default fixed hand evaluator')
    parser.add_argument('--depth',type=int,default=3)
    parser.add_argument('--nodes',type=int,default=192)
    parser.add_argument('--seconds',type=float)
    args=parser.parse_args()
    position=Position.from_dict(json.loads(args.position.read_text())) if args.position else initial_position()
    evaluator=FrozenEvaluator.load(args.model) if args.model else handcrafted
    print(json.dumps(search(position,evaluator,max_depth=args.depth,max_nodes=args.nodes,time_limit=args.seconds).to_dict()))
