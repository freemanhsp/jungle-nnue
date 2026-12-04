"""Choose a legal move on a complete state with the shared search baseline."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.engine.evaluation import FrozenEvaluator, handcrafted
from jungle_nnue.engine.rules import Position, initial_position
from jungle_nnue.engine.search import search
from jungle_nnue.engine.optimized_search import search as optimized_search

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--position',type=Path,help='complete jungle-position-v1 JSON; default standard opening')
    parser.add_argument('--model',type=Path,help='portable frozen evaluator; default fixed hand evaluator')
    parser.add_argument('--algorithm',choices=('legacy','optimized'),default='legacy')
    parser.add_argument('--depth',type=int)
    parser.add_argument('--nodes',type=int)
    parser.add_argument('--seconds',type=float)
    args=parser.parse_args()
    position=Position.from_dict(json.loads(args.position.read_text())) if args.position else initial_position()
    evaluator=FrozenEvaluator.load(args.model) if args.model else handcrafted
    optimized=args.algorithm=='optimized'
    fn=optimized_search if optimized else search
    depth=args.depth if args.depth is not None else (64 if optimized else 3)
    nodes=args.nodes if args.nodes is not None else (2000000 if optimized else 192)
    seconds=args.seconds if args.seconds is not None else (1. if optimized else None)
    print(json.dumps(fn(position,evaluator,max_depth=depth,max_nodes=nodes,time_limit=seconds).to_dict()))
