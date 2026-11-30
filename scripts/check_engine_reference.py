"""Optional local, bounded rule/context source differential."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.engine.reference_check import check_reference

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol',type=Path,default=Path('configs/experiments/rules-search-baseline-v1.json'))
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    report = check_reference(Path.cwd(),json.loads(args.protocol.read_text()),args.output)
    print(json.dumps(report,ensure_ascii=False))
