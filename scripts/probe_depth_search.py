"""Cost-only probe of the frozen search on predeclared complete development states."""

from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.supervision_study import committed_config
from jungle_nnue.engine.diagnostic import load_evaluators
from jungle_nnue.engine.rules import Position
from jungle_nnue.engine.search import search


def run(root, protocol):
    config = committed_config(root, protocol)
    output = root / config['output']
    if output.exists():
        raise ValueError('preserve previous cost probe')
    for item in config['inputs'].values():
        if sha256_file(root / item['path']) != item['sha256']:
            raise ValueError('frozen cost input changed')
    previous = json.loads((root / config['inputs']['previous_result']['path']).read_text())
    for path, expected in previous['code_sha256'].items():
        if sha256_file(root / path) != expected:
            raise ValueError('preserve frozen search and evaluators')
    cases = json.loads((root / config['inputs']['cases']['path']).read_text())['cases']
    states = [(c['id'], c['position']) for c in cases if c['kind'] == 'loss' and not c['mirrored']]
    openings = json.loads((root / config['inputs']['openings']['path']).read_text())['games']
    states.extend((f'opening{i}', g['final']) for i, g in enumerate(openings))
    models = load_evaluators(root, json.loads((root / config['inputs']['exports']['path']).read_text()))
    start = time.perf_counter()
    rows = []
    for identifier, p in states:
        for label in config['evaluators']:
            remaining = config['runtime_limit_seconds'] - (time.perf_counter() - start)
            if remaining <= 0:
                break
            result = search(Position.from_dict(p), models[label], max_depth=config['depth'],
                            max_nodes=config['max_nodes'], time_limit=min(30., remaining))
            rows.append({'case': identifier, 'evaluator': label, 'search': result.to_dict()})
        if time.perf_counter() - start >= config['runtime_limit_seconds']:
            break
    code = [*sorted((root / 'src/jungle_nnue/engine').glob('*.py')),
            root / 'scripts/probe_depth_search.py']
    report = {'schema': 'jungle-search-depth-cost-v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
              'protocol_path': protocol.relative_to(root).as_posix(), 'protocol_sha256': sha256_file(protocol),
              'protocol': config, 'code_sha256': {p.relative_to(root).as_posix(): sha256_file(p) for p in code},
              'python': platform.python_version(), 'platform': platform.platform(),
              'rows': rows, 'expected_rows': len(states) * len(config['evaluators']),
              'seconds': time.perf_counter() - start, 'new_training': False, 'new_games': False,
              'old_d_e_opened': False, 'scope': 'cost/depth feasibility on observed states; no model selection'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'rows': len(rows), 'seconds': report['seconds'],
                      'max_nodes': max(r['search']['nodes'] for r in rows),
                      'max_seconds': max(r['search']['seconds'] for r in rows)}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, default=Path('configs/experiments/search-depth-cost-v1.json'))
    args = parser.parse_args()
    run(Path.cwd(), Path.cwd() / args.protocol)
