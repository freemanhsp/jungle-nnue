"""Import, prepare, launch, stop, resume and inspect complete TRAIN transfers."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.label_transfer import import_transfer, verify_transfer
from jungle_nnue.data.label_transfer_pipeline import configuration, prepare, run, save, status


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=root / 'configs/data/cuda-label-transfer-100k-v1.json')
    actions = parser.add_subparsers(dest='action', required=True)
    importer = actions.add_parser('import')
    importer.add_argument('archive', type=Path)
    importer.add_argument('--sha256')
    for name in ('check', 'prepare', 'status', 'stop'):
        actions.add_parser(name)
    for name in ('run', 'launch'):
        runner = actions.add_parser(name)
        runner.add_argument('--output', type=Path, required=True)
        runner.add_argument('--max-labels', type=int)
        runner.add_argument('--recover-lock', action='store_true')
        runner.add_argument('--clear-stop', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.plan.read_text())
    if args.action == 'import':
        result = import_transfer(args.archive, root / cfg['bundle'], args.sha256)
        save((root / cfg['bundle']).parent / 'verification.json', result)
    elif args.action == 'check':
        result = verify_transfer(root / cfg['bundle'])
    elif args.action == 'prepare':
        result = prepare(root, args.plan)
    elif args.action == 'status':
        result = status(root, args.plan)
    elif args.action == 'stop':
        cfg = configuration(root, args.plan)
        stop = Path(str(root / cfg['db']) + '.STOP')
        stop.write_text('requested by CLI' + chr(10))
        result = {'stop_requested': True, 'file': str(stop)}
    elif args.action == 'run':
        result = run(root, args.plan, args.output, max_labels=args.max_labels,
                     recover_lock=args.recover_lock, clear_stop=args.clear_stop)
    else:
        configuration(root, args.plan)
        output = args.output.resolve()
        if output.exists() or output.with_suffix('.launch.json').exists():
            raise FileExistsError('launch output already exists')
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-B', str(Path(__file__).resolve()),
                   '--plan', str(args.plan.resolve()), 'run', '--output', str(output)]
        if args.max_labels is not None:
            command += ['--max-labels', str(args.max_labels)]
        if args.recover_lock:
            command.append('--recover-lock')
        if args.clear_stop:
            command.append('--clear-stop')
        log = output.with_suffix('.log')
        with log.open('x') as stream:
            process = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        result = {'pid': process.pid, 'command': command, 'log': str(log), 'cwd': str(root),
                  'started_utc': datetime.now(timezone.utc).isoformat()}
        save(output.with_suffix('.launch.json'), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result.get('status') in ('stopped_on_error', 'failed_jobs_review_required',
        'interrupted_review_or_resume_required') else 0


if __name__ == '__main__':
    raise SystemExit(main())
