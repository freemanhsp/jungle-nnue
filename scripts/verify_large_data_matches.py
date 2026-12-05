"""Verify saved match identities, reuse proofs, arithmetic and audit receipts."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    root = Path.cwd(); protocol = root / 'configs/experiments/large-data-matches-v1.json'
    cfg = json.loads(protocol.read_text()); base = root / cfg['output']
    started = time.perf_counter(); result = json.loads((base / 'result.json').read_text())
    if result['protocol_sha256'] != sha(protocol) or result['git_dirty']:
        raise ValueError('match protocol/source identity differs')
    hashes = 0
    def bound(path, expected):
        nonlocal hashes
        if sha(root / path) != expected:
            raise ValueError('bound artifact changed: ' + str(path))
        hashes += 1
    for path, digest in result['code_sha256'].items():
        bound(path, digest)
    for key in ('training_result', 'training_verification', 'forbidden'):
        bound(cfg[key]['path'], cfg[key]['sha256'])
    for item in cfg['players'].values():
        bound(item['path'], item['sha256'])
    training = json.loads((root / cfg['training_result']['path']).read_text())
    selected = {}
    for trial in training['trials']:
        if trial['seed'] == 1729:
            for choice in trial['selections'].values():
                selected[choice['condition']] = choice['selected_sha256'], trial['spec']
    for trial in training['historical']:
        if trial['seed'] == 1729:
            selected[trial['condition']] = trial['selected_sha256'], trial['spec']
    for name, item in cfg['players'].items():
        if selected[name] != (item['state_sha256'], item['spec']):
            raise ValueError('reuse state differs from independently verified selected model')
    expected = [{'id': f'pair{pi}-opening{oi}-swap{swap}', 'pair': pair,
        'opening_index': oi, 'swap': swap, 'black': pair[swap], 'white': pair[1-swap]}
        for pi, pair in enumerate(cfg['pairs']) for oi in range(cfg['opening_count']) for swap in (0, 1)]
    if len(result['games']) > len(expected) or result['expected_games'] != len(expected):
        raise ValueError('comparison inventory differs')
    identity = {key: result[key] for key in ('git_head', 'git_dirty', 'protocol_sha256', 'code_sha256')}
    # production provenance also stores only these four fields.
    actual = {}; totals = Counter(); maximum = 0.; played_nodes = 0
    def equivalence(assignment):
        def key(name):
            if name == 'handcrafted':
                return ('handcrafted',)
            return (cfg['players'][name]['state_sha256'],
                    json.dumps(cfg['players'][name]['spec'], sort_keys=True))
        return assignment['opening_index'], key(assignment['black']), key(assignment['white'])
    for index, row in enumerate(result['games']):
        assignment = expected[index]
        if any(row[k] != v for k, v in assignment.items()):
            raise ValueError('comparison assignment differs')
        if 'reused_from' in row:
            source = actual.get(row['reused_from'])
            if source is None or equivalence(source) != equivalence(row) or not source['complete']:
                raise ValueError('invalid state/color/opening reuse proof')
            if row['source_assignment'] != {k: source[k] for k in assignment}:
                raise ValueError('reuse source assignment differs')
            for field in ('path', 'sha256', 'nodes', 'seconds', 'result', 'turns', 'complete'):
                if row[field] != source[field]:
                    raise ValueError('reuse altered original match evidence')
            totals['reused_comparisons'] += 1
            continue
        bound(row['path'], row['sha256'])
        path = root / row['path']; document = json.loads(path.read_text())
        receipt = json.loads(path.with_name(path.stem + '-audit.json').read_text())
        if receipt['game_sha256'] != row['sha256'] or receipt['identity'] != identity:
            raise ValueError('independent replay/PV audit receipt differs')
        if any(document[k] != v for k, v in assignment.items()):
            raise ValueError('saved real game assignment differs')
        nodes = sum(t['search']['nodes'] for t in document['turns'])
        seconds = sum(t['search']['seconds'] for t in document['turns'])
        rejected = document['rejected_search']
        if rejected:
            nodes += rejected['search']['nodes']; seconds += rejected['search']['seconds']
        if (nodes != row['nodes'] or abs(seconds - row['seconds']) > 1e-9
                or len(document['turns']) != row['turns'] or document['log']['result'] != row['result']
                or document['complete'] != row['complete']):
            raise ValueError('real game arithmetic differs')
        if row['complete'] != (row['result'] is not None):
            raise ValueError('completion/result distinction differs')
        if any(t['search']['completed_depth'] != 2 and t['search']['stop_reason'] != 'proven_win'
               for t in document['turns']):
            raise ValueError('a shallow or incomplete search was played')
        checks = receipt['verification']['checks']
        if checks.get('turns', 0) != len(document['turns']) or checks.get('pv_moves', 0) != sum(len(t['search']['pv']) for t in document['turns']):
            raise ValueError('PV/real move audit counts differ')
        maximum = max(maximum, receipt['verification']['maximum_score_error'])
        totals.update(checks); totals['physical_games'] += 1; played_nodes += nodes
        actual[row['id']] = row
    summaries = {}
    for first, second in cfg['pairs']:
        rows = [g for g in result['games'] if g['pair'] == [first, second] and g['complete']]
        scores = [.5 if not g['result']['winner'] else
                  float((g['black'] if g['result']['winner'] == 1 else g['white']) == first) for g in rows]
        summaries[first + ' / ' + second] = {'games': len(rows), 'wins': scores.count(1.),
            'draws': scores.count(.5), 'losses': scores.count(0.),
            'score_fraction': sum(scores) / len(scores) if scores else None,
            'mean_played_plies': sum(g['turns'] for g in rows) / len(rows) if rows else None,
            'terminal_reasons': dict(Counter(g['result']['reason'] for g in rows))}
    complete = len(result['games']) == len(expected) and all(g['complete'] for g in result['games'])
    if (summaries != result['summary'] or complete != result['complete']
            or played_nodes != result['charged_nodes']
            or totals['physical_games'] != result['physical_games']
            or totals['reused_comparisons'] != result['reused_comparisons']
            or played_nodes > cfg['limits']['nodes'] or result['elapsed_seconds'] > cfg['limits']['seconds']):
        raise ValueError('batch totals, outcomes or budget differ')
    report = {'schema': 'jungle-large-data-match-saved-verification-v1', 'record_date': '2026-12-05',
        'passed': True, 'complete': complete, 'comparisons': len(result['games']),
        'counts': dict(totals), 'charged_nodes': played_nodes, 'maximum_portable_score_error': maximum,
        'result_sha256': sha(base / 'result.json'), 'protocol_sha256': sha(protocol),
        'verifier_sha256': sha(Path(__file__)), 'files_hashed': hashes,
        'independent_replay_and_pv_audits': 'all physical games audited during run; saved receipts rebound here',
        'summary': summaries, 'elapsed_seconds': time.perf_counter() - started,
        'new_teacher_calls': 0, 'new_inference_calls': 0, 'confirmation_opened': False}
    (base / 'verification.json').write_text(json.dumps(report, indent=2) + chr(10))
    print(json.dumps({k: v for k, v in report.items() if k != 'summary'}, indent=2))


if __name__ == '__main__':
    main()
