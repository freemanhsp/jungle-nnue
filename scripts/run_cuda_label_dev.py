"""Import, build, and compare isolated completed-TRAIN CUDA fixtures."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.label_dev_bundle import import_bundle, verify_bundle
from jungle_nnue.data.cuda_label_dev import run, compare, inspect
from jungle_nnue.engine.teacher_cuda import build


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=root / 'artifacts/data/label-dev/2026-12-04')
    parser.add_argument('--protocol', type=Path, default=root / 'configs/experiments/teacher-cuda-dev-v1.json')
    actions = parser.add_subparsers(dest='action', required=True)
    importer = actions.add_parser('import')
    importer.add_argument('archive', type=Path)
    actions.add_parser('check')
    builder = actions.add_parser('build')
    builder.add_argument('--cudnn-root', type=Path, required=True)
    builder.add_argument('--architectures', default='89')
    builder.add_argument('--jobs', type=int, default=4)
    inspector = actions.add_parser('inspect')
    inspector.add_argument('--name', default='inspect-01')
    runner = actions.add_parser('run')
    runner.add_argument('--output', type=Path, required=True)
    runner.add_argument('--db', type=Path, default=root / 'artifacts/data/label-dev/cuda/labels.sqlite3')
    runner.add_argument('--limit', type=int, default=64)
    runner.add_argument('--seconds', type=float, default=900)
    reporter = actions.add_parser('compare')
    reporter.add_argument('--db', type=Path, required=True)
    reporter.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'import':
        result = import_bundle(args.archive, args.bundle)
    elif args.action == 'check':
        result = verify_bundle(args.bundle)
    elif args.action == 'build':
        result = build(root, args.protocol, cudnn_root=args.cudnn_root,
                       architectures=args.architectures, jobs=args.jobs)
    elif args.action == 'inspect':
        result = inspect(root, args.bundle, args.protocol, args.name)
    elif args.action == 'run':
        result = run(root, args.bundle, args.protocol, args.db, args.output,
                     limit=args.limit, seconds=args.seconds)
    else:
        result = compare(root, args.bundle, args.protocol, args.db, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get('passed', result.get('complete', True)) else 1


if __name__ == '__main__':
    raise SystemExit(main())
