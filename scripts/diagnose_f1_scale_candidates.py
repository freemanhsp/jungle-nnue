"""Post hoc dev candidate-scope check from frozen predictions; no inference."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.standard_training_inputs import load
from jungle_nnue.engine.rules import Position, adjudicate
from jungle_nnue.standard_evaluation import decision_scores


def run(output):
    base = ROOT / 'artifacts/runs/f1-data-scale/v1'
    protocol = ROOT / 'configs/experiments/f1-scale-training-v1.json'
    cfg = json.loads(protocol.read_text())
    manifest_path = ROOT / cfg['inputs']['manifest']['path']
    if sha256_file(manifest_path) != cfg['inputs']['manifest']['sha256']:
        raise ValueError('frozen manifest changed')
    manifest = json.loads(manifest_path.read_text())
    rows = load(ROOT, manifest)['dev']
    raw_path = ROOT / manifest['splits']['dev']['path']
    raw = [json.loads(line) for line in raw_path.read_text().splitlines()]
    by_parent = defaultdict(list)
    for row in raw:
        if row['sample_kind'] in ('natural', 'uniform-alternative'):
            by_parent[row['parent_id']].append(row)
        elif row['sample_kind'] not in ('anchor', 'teacher-recommendation'):
            raise ValueError('unknown candidate scope')
    decisions = []
    for parent, children in sorted(by_parent.items()):
        if len(children) < 2:
            continue
        if len({r['group_id'] for r in children}) != 1:
            raise ValueError('candidate family spans components')
        # Raw rows retain terminal children: filtering them first would change
        # the family, its truth gap, and whether it is eligible for model scoring.
        truth = [r['target_wld'][1] - r['target_wld'][0] for r in children]
        inventory = {tuple(sorted(x for x in r['position']['board'] if x))
                     for r in children}
        decisions.append({
            'parent_id': parent, 'group_id': children[0]['group_id'],
            'children': [r['id'] for r in children],
            'parent_utilities': truth, 'gap': max(truth) - min(truth),
            'all_children_nonterminal': all(
                adjudicate(Position.from_dict(r['position'])) is None for r in children),
            'same_inventory': len(inventory) == 1})
    same = [d for d in decisions if d['same_inventory']]
    training_path = base / 'training/result.json'
    verification_path = base / 'training/verification.json'
    training = json.loads(training_path.read_text())
    verification = json.loads(verification_path.read_text())
    if not verification['passed'] or verification['result_sha256'] != sha256_file(training_path):
        raise ValueError('training result is not verified')
    expected = {(level, seed) for level in 'ABC' for seed in (1729, 1730, 1731)}
    if {(r['level'], r['seed']) for r in training['trials']} != expected or len(training['trials']) != 9:
        raise ValueError('frozen nine-model inventory changed')
    trials = []
    for trial in training['trials']:
        path = (ROOT / trial['path']).parent / 'dev-predictions.json.gz'
        if sha256_file(path) != trial['files_sha256'][path.name]:
            raise ValueError('saved dev predictions changed')
        with gzip.open(path, 'rt') as stream:
            saved = json.load(stream)
        if saved['ids'] != [r['id'] for r in rows] or len(saved['probabilities']) != len(rows):
            raise ValueError('saved dev prediction membership differs')
        trials.append({'level': trial['level'], 'seed': trial['seed'],
                       'prediction_path': path.relative_to(ROOT).as_posix(),
                       'prediction_sha256': sha256_file(path),
                       'same_inventory': decision_scores(rows, saved['probabilities'], same)})
    summary = {}
    for level in 'ABC':
        selected = [r['same_inventory'] for r in trials if r['level'] == level]
        summary[level] = {k: sum(r[k] for r in selected) / len(selected)
                          for k in ('teacher_utility_regret', 'top_choice_accuracy')}
        for key in ('decision_groups', 'components'):
            if len({r[key] for r in selected}) != 1:
                raise ValueError('cross-model scoring membership differs')
            summary[level][key] = selected[0][key]
    sources = [protocol, manifest_path, raw_path, training_path, verification_path,
               Path(__file__), ROOT / 'src/jungle_nnue/data/standard_training_inputs.py',
               ROOT / 'src/jungle_nnue/standard_evaluation.py',
               ROOT / 'src/jungle_nnue/engine/rules.py']
    result = {'record_date': '2026-12-02', 'post_hoc': True,
              'scope': 'new dev: natural and uniform-alternative children only',
              'selection_changed': False, 'new_training': False, 'new_inference': False,
              'teacher_calls': 0, 'confirmation_read': False,
              'prespecified_analysis_changed': False,
              'summary': summary, 'trials': trials, 'candidate_families': decisions,
              'source_sha256': {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sources}}
    with output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'artifacts/runs/f1-data-scale/v1/analysis/natural-dev-ranking.json')
    run(parser.parse_args().output)
