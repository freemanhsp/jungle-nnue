"""Run the committed frozen-CNN forward/cost pilot or common-search games."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.engine.cnn_match import probe,run

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('probe','matches'));p.add_argument('--protocol',type=Path,required=True)
    a=p.parse_args();root=Path.cwd()
    result=(probe if a.mode=='probe' else run)(root,root/a.protocol)
    print({k:v for k,v in result.items() if k in ('forward_checks','forward_max_error','estimates','chosen_common_depth','complete','summary','elapsed_seconds')})
