"""Summarize verified saved scale-study outputs without model inference."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import statistics


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def compact(value):
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items() if k != 'per_component'}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return value


def main():
    root = Path.cwd(); run = root / 'artifacts/runs/large-data/v1'; out = root / 'docs/experiments/large-data'
    out.mkdir(parents=True, exist_ok=True)
    result = json.loads((run / 'training/result.json').read_text())
    verification = json.loads((run / 'training/verification.json').read_text())
    if not verification['passed'] or verification['training_result_sha256'] != digest(run / 'training/result.json'):
        raise ValueError('independent training verification is required')
    def write(name, value):
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + chr(10))
    write('training-evidence.json', {'record_date': '2026-12-05', **compact(result),
        'result_sha256': digest(run / 'training/result.json')})
    (out / 'verification.json').write_bytes((run / 'training/verification.json').read_bytes())
    records = []; curves = []
    for trial in result['trials']:
        curve = json.loads((root / trial['curve_path']).read_text())
        for point in curve:
            curves.append({'architecture': trial['architecture'], 'data': trial['data_condition'],
                'seed': trial['seed'], 'step': point['step'],
                'dev_kl': point['scores']['dev']['metrics']['teacher_kl'],
                'natural_kl': point['scores']['natural']['metrics']['teacher_kl'],
                'restart_probe_kl': point['scores']['restart_probe']['metrics']['teacher_kl'],
                'train_probe_objective': point['train_objective_kl_probe']})
        for budget, selection in trial['selections'].items():
            dev = selection['scores']['dev']; exposure = selection['exposure']['restart']
            records.append({'architecture': trial['architecture'], 'data': trial['data_condition'],
                'budget': budget, 'seed': trial['seed'], 'parameters': trial['parameters'],
                'step': selection['selected_step'], 'dev_kl': dev['metrics']['teacher_kl'],
                'dev_mse': dev['metrics']['utility_mse'],
                'same_inventory_regret': dev['same_inventory_decisions']['teacher_utility_regret'],
                'same_inventory_top_choice': dev['same_inventory_decisions']['top_choice_accuracy'],
                'ordinary_kl': dev['strata']['O']['teacher_kl'], 'leaf_kl': dev['strata']['L']['teacher_kl'],
                'natural_kl': selection['scores']['natural']['metrics']['teacher_kl'],
                'restart_kl': selection['scores']['restart']['metrics']['teacher_kl'],
                'unique_restart_at_selection': exposure['unique_rows_seen'],
                'restart_components_at_selection': exposure['components_seen'],
                'unique_restart_at_end': trial['exposure']['restart']['unique_rows_seen'],
                'model_path': selection['path']})
    for trial in result['historical']:
        dev = trial['scores']['dev']
        records.append({'architecture': trial['architecture'], 'data': 'Mac-R10', 'budget': 'S',
            'seed': trial['seed'], 'parameters': trial['parameters'], 'step': trial['selected_step'],
            'dev_kl': dev['metrics']['teacher_kl'], 'dev_mse': dev['metrics']['utility_mse'],
            'same_inventory_regret': dev['same_inventory_decisions']['teacher_utility_regret'],
            'same_inventory_top_choice': dev['same_inventory_decisions']['top_choice_accuracy'],
            'ordinary_kl': dev['strata']['O']['teacher_kl'], 'leaf_kl': dev['strata']['L']['teacher_kl'],
            'natural_kl': trial['scores']['natural']['metrics']['teacher_kl'],
            'restart_kl': trial['scores']['restart']['metrics']['teacher_kl'],
            'model_path': trial['path']})
    for name, values in [('selected-models.csv', records), ('learning-curves.csv', curves)]:
        keys = list(dict.fromkeys(k for value in values for k in value))
        with (out / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader(); writer.writerows(values)
    grouped = {}; architectures = list(dict.fromkeys(r['architecture'] for r in records))
    for architecture in architectures:
        for data, budget in [('Mac-R10', 'S'), ('C10', 'S'), ('C100', 'S'), ('C10', 'L'), ('C100', 'L')]:
            members = [r for r in records if (r['architecture'], r['data'], r['budget']) == (architecture, data, budget)]
            grouped[architecture + '-' + data + '-' + budget] = {
                'steps': [r['step'] for r in members],
                **{k: statistics.mean(r[k] for r in members) for k in ('dev_kl', 'dev_mse', 'same_inventory_regret',
                    'same_inventory_top_choice', 'ordinary_kl', 'leaf_kl', 'natural_kl', 'restart_kl')},
                'dev_kl_range': [min(r['dev_kl'] for r in members), max(r['dev_kl'] for r in members)]}
    contrasts = {}
    for architecture in architectures:
        contrasts[architecture] = {}
        for budget in ('S', 'L'):
            small = grouped[architecture + '-C10-' + budget]; large = grouped[architecture + '-C100-' + budget]
            contrasts[architecture][budget] = {'kl_difference_C100_minus_C10': large['dev_kl'] - small['dev_kl'],
                'kl_relative_reduction': 1 - large['dev_kl'] / small['dev_kl'],
                'regret_difference_C100_minus_C10': large['same_inventory_regret'] - small['same_inventory_regret']}
    write('summary.json', {'record_date': '2026-12-05', 'development_only': True,
        'groups': grouped, 'same_backend_contrasts': contrasts})
    mean_curves = {}
    for architecture in architectures:
        for data in ('C10', 'C100'):
            points = []
            for step in sorted({r['step'] for r in curves}):
                members = [r for r in curves if (r['architecture'], r['data'], r['step']) == (architecture, data, step)]
                points.append({'step': step, 'dev': statistics.mean(r['dev_kl'] for r in members),
                               'objective': statistics.mean(r['train_probe_objective'] for r in members)})
            mean_curves[architecture + '-' + data] = points
    tree = ast.parse((root / 'scripts/summarize_capacity_restart.py').read_text())
    template = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                    and isinstance(n.value, str) and n.value.startswith('<!doctype html>'))
    template = template.replace('2026-12-04', '2026-12-05').replace('6144', '24576')
    template = template.replace("['N','R10']", "['C10','C100']").replace('蓝：N；红：R10', '蓝：C10；红：C100')
    template = template.replace('容量与关系模型学习曲线', 'CUDA一万与十万标签学习曲线')
    template = template.replace('新标签下的容量与关系模型', '同后端一万与十万标签')
    template = template.replace('R10训练目标为0.75自然＋0.25重启。',
        '训练虚线为0.75完整自然池＋0.25固定重启分量探针的近似目标。')
    (out / 'learning-curves.html').write_text(template.replace('DATA', json.dumps(mean_curves, allow_nan=False)))
    print(json.dumps({'groups': grouped, 'contrasts': contrasts}, indent=2))


if __name__ == '__main__':
    main()
