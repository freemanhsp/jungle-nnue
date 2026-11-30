"""Complete-game generation, fixed teacher labeling, saved audit; no training entry."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.data.standard_dataset import generate, run_labels, prepare
from jungle_nnue.data.standard_dataset_audit import audit, stability

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('generate','labels','prepare','stability','audit'))
    parser.add_argument('--protocol',type=Path)
    args=parser.parse_args(); root=Path(__file__).resolve().parents[1]
    protocol=args.protocol or Path('configs/experiments/standard-dataset-v1.json' if args.mode=='generate' else 'configs/experiments/standard-dataset-labels-v2.json')
    result={'generate':generate,'labels':run_labels,'prepare':prepare,'stability':stability,'audit':audit}[args.mode](root,protocol)
    print(result,flush=True)
