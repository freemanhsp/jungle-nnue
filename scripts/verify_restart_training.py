"""Recompute saved learning curves and restore all nine F1 checkpoints."""
import csv
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from jungle_nnue.data.development import sha256_file
from jungle_nnue.standard_training import initialize
from jungle_nnue.supervision_training import digest_state


def main():
    root = Path.cwd(); folder = root / 'artifacts/runs/f1-restart/v1/training'
    protocol = root / 'configs/experiments/f1-restart-v1.json'
    cfg = json.loads(protocol.read_text()); result = json.loads((folder / 'result.json').read_text())
    started = time.perf_counter()
    if sha256_file(protocol) != result['protocol_sha256']:
        raise ValueError('training protocol changed')
    for file, expected in result['code_sha256'].items():
        if sha256_file(root / file) != expected:
            raise ValueError('frozen training code changed: ' + file)
    rows = {}
    for name in ('natural', 'dev', 'r2000', 'r10000'):
        item = cfg['inputs'][name]; path = root / item['path']
        if sha256_file(path) != item['sha256']:
            raise ValueError('bound training rows changed')
        rows[name] = [json.loads(line) for line in path.read_text().splitlines()]

    def metrics(domain, path):
        rs = rows[domain]
        with gzip.open(path, 'rt') as stream:
            saved = json.load(stream)
        if saved['ids'] != [r['id'] for r in rs]:
            raise ValueError('prediction identity differs')
        p = np.asarray(saved['probabilities']); q = np.asarray([r['target_wld'] for r in rs])
        if p.shape != q.shape or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-6):
            raise ValueError('invalid saved prediction')
        totals = {}
        for row in rs:
            g = row['group_id']; totals[g] = totals.get(g, 0.) + row['weight']
        weights = np.asarray([r['weight'] / totals[r['group_id']] / len(totals) for r in rs])
        ce = float(weights @ -(q * np.log(np.maximum(p, 1e-12))).sum(1))
        entropy = float(weights @ -(q * np.log(np.maximum(q, 1e-12))).sum(1))
        return {'teacher_cross_entropy': ce, 'teacher_entropy': entropy, 'teacher_kl': ce-entropy,
                'utility_mse': float(weights @ ((p[:, 0]-p[:, 1])-(q[:, 0]-q[:, 1]))**2)}

    checked = 0; maximum = 0.; records = []; checkpoints = []
    for trial in result['trials']:
        path = (root / trial['path']).parent
        if sha256_file(root / trial['checkpoint_path']) != trial['checkpoint_sha256']:
            raise ValueError('checkpoint changed')
        cp = torch.load(root / trial['checkpoint_path'], map_location='cpu', weights_only=True)
        if (cp['schema'] != 'jungle-restart-checkpoint-v1' or cp['protocol_sha256'] != result['protocol_sha256']
                or cp['seed'] != trial['seed'] or cp['condition'] != trial['condition'] or cp['step'] != trial['selected_step']):
            raise ValueError('saved checkpoint identity differs')
        model = initialize('f1-h64', trial['seed']); model.load_state_dict(cp['model'], strict=True)
        if digest_state(model) != trial['selected_sha256']:
            raise ValueError('checkpoint restoration differs')
        checkpoints.append({'condition': trial['condition'], 'seed': trial['seed'], 'step': trial['selected_step'],
                            'restored_sha256': digest_state(model)})
        domains = {'natural': 'natural', 'dev': 'dev'}
        if cfg['conditions'][trial['condition']]:
            domains['restart'] = cfg['conditions'][trial['condition']]
        curve = json.loads((path / 'curve.json').read_text()); best = None
        for point in curve:
            for name, domain in domains.items():
                actual = metrics(domain, path / f"step{point['step']}-{name}.json.gz")
                for key, value in actual.items():
                    maximum = max(maximum, abs(value - point['scores'][name]['metrics'][key]))
                records.append({'condition': trial['condition'], 'seed': trial['seed'], 'step': point['step'],
                                'domain': name, **actual})
                checked += 1
                if name == 'dev' and (best is None or actual['teacher_kl'] < best[1]):
                    best = (point['step'], actual['teacher_kl'])
        if best[0] != trial['selected_step']:
            raise ValueError('earliest minimum selection differs')
        for name, domain in domains.items():
            actual = metrics(domain, path / (name + '-predictions.json.gz'))
            for key, value in actual.items():
                maximum = max(maximum, abs(value-trial['scores'][name]['metrics'][key]))
            checked += 1
    if maximum > 1e-10:
        raise ValueError('independent metrics differ')
    output = root / 'docs/experiments/f1-restart'
    with (output / 'learning-curves.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    report = {'schema': 'jungle-restart-saved-verification-v1', 'record_date': '2026-12-04',
              'training_result_sha256': sha256_file(folder / 'result.json'),
              'verifier_sha256': sha256_file(Path(__file__)), 'passed': True,
              'prediction_files_recomputed': checked, 'maximum_metric_difference': maximum,
              'checkpoints_restored': checkpoints, 'confirmation_opened': False,
              'elapsed_seconds': time.perf_counter()-started}
    (output / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'checkpoints_restored'}, indent=2))


if __name__ == '__main__':
    main()
