"""Check saved game/audit bindings and independently count match outcomes."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path.cwd(); tick = time.perf_counter()
    cfg_path = root / 'configs/experiments/capacity-restart-matches-v1.json'
    cfg = json.loads(cfg_path.read_text()); base = root / cfg['output']
    report_path = base / 'result.json'; r = json.loads(report_path.read_text())
    if not r['complete'] or r['expected_games'] != 160 or len(r['games']) != 160 or r['protocol_sha256'] != sha(cfg_path):
        raise ValueError('complete frozen match result required')
    for path, digest in r['code_sha256'].items():
        if sha(root / path) != digest:
            raise ValueError('audited source changed')
    for item in [cfg['training_result'], cfg['data_protocol'], *cfg['players'].values()]:
        if sha(root / item['path']) != item['sha256']:
            raise ValueError('bound model or input changed')
    identity = {k: r[k] for k in ('protocol_sha256', 'training_result', 'data_protocol', 'players', 'code_sha256')}
    by_pair = {}; nodes = turns = 0; checks = Counter(); seen = set()
    for item in r['games']:
        key = tuple(item['pair']); assignment = (key, item['opening_index'], item['swap'])
        if assignment in seen:
            raise ValueError('duplicate color/opening game')
        seen.add(assignment)
        path = root / item['path']; game = json.loads(path.read_text())
        audit = json.loads(path.with_name(path.stem + '-audit.json').read_text())
        if (sha(path) != item['sha256'] or audit['game_sha256'] != item['sha256']
                or audit['identity'] != identity or not game['complete'] or game['rejected_search'] is not None
                or game['log']['result'] != item['result']
                or any(game[k] != item[k] for k in ('id', 'pair', 'opening_index', 'swap', 'black', 'white'))):
            raise ValueError('game or independent audit binding differs')
        expected_black, expected_white = key if item['swap'] == 0 else key[::-1]
        if (item['black'], item['white']) != (expected_black, expected_white):
            raise ValueError('color assignment differs')
        n = sum(t['search']['nodes'] for t in game['turns'])
        if n != item['nodes'] or len(game['turns']) != item['turns']:
            raise ValueError('search work accounting differs')
        nodes += n; turns += len(game['turns']); checks.update(audit['verification']['checks'])
        winner = game['log']['result']['winner']
        outcome = 'draws' if winner == 0 else ('wins' if game['black' if winner == 1 else 'white'] == key[0] else 'losses')
        entry = by_pair.setdefault(key, {'wins': 0, 'draws': 0, 'losses': 0, 'turns': 0, 'reasons': Counter()})
        entry[outcome] += 1; entry['turns'] += len(game['turns']); entry['reasons'][item['result']['reason']] += 1
    expected = {(tuple(p), o, s) for p in cfg['matches']['pairs'] for o in range(8) for s in (0, 1)}
    if seen != expected or nodes != r['charged_nodes'] or checks['turns'] != turns:
        raise ValueError('complete assignment or audit work differs')
    summary = {}
    for pair, v in by_pair.items():
        summary[' / '.join(pair)] = {'games': 16, **{k: v[k] for k in ('wins', 'draws', 'losses')},
            'score_fraction': (v['wins'] + .5 * v['draws']) / 16,
            'mean_played_plies': v['turns'] / 16, 'terminal_reasons': dict(v['reasons'])}
    if summary != r['summary']:
        raise ValueError('independent outcome summary differs')
    for name, key in [('openings.json', 'opening_sha256'), ('forward.json', 'forward_sha256')]:
        if sha(base / name) != r[key]:
            raise ValueError('opening or forward evidence changed')
    out = root / 'docs/experiments/capacity-restart'
    result = {'record_date': '2026-12-04', 'passed': True, 'matches_sha256': sha(report_path),
        'verifier_sha256': sha(Path(__file__)), 'games': len(seen), 'nodes': nodes, 'turns': turns,
        'existing_independent_audit_checks': dict(checks), 'summary': summary,
        'new_inference_calls': 0, 'new_games': 0, 'elapsed_seconds': time.perf_counter() - tick}
    (out / 'matches-verification.json').write_text(json.dumps(result, indent=2) + chr(10))
    (out / 'matches-evidence.json').write_bytes(report_path.read_bytes())
    sizes = {d.name: sum(p.stat().st_size for p in d.rglob('*') if p.is_file()) for d in base.parent.iterdir() if d.is_dir()}
    resources = {'record_date': '2026-12-04', 'training_seconds': json.loads((base.parent / 'training/result.json').read_text())['elapsed_seconds'],
        'match_seconds': r['elapsed_seconds'], 'bytes_by_directory': sizes, 'total_artifact_bytes': sum(sizes.values()),
        'raw_artifacts_git_ignored': True, 'new_teacher_calls': 0}
    (out / 'resources.json').write_text(json.dumps(resources, indent=2) + chr(10))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
