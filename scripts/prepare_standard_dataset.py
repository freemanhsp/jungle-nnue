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
    parser.add_argument('--protocol',type=Path,default=Path('configs/experiments/standard-dataset-v1.json'))
    args=parser.parse_args(); root=Path(__file__).resolve().parents[1]
    result={'generate':generate,'labels':run_labels,'prepare':prepare,'stability':stability,'audit':audit}[args.mode](root,args.protocol)
    print(result,flush=True)
