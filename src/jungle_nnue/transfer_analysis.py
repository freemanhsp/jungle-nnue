"""Recompute saved train/dev transfer predictions, selection and coverage."""
from collections import defaultdict
import gzip
import json
import time

import numpy as np

from .data.development import sha256_file
from .data.standard_training_inputs import load
from .data.supervision_study import committed_config
from .features import extract_features, FEATURE_SCHEMA
from .engine.teacher import write_json
from .method_transfer import bindings, scores, decision_sets, summarize


def verify(root,protocol):
    cfg=committed_config(root,protocol);bindings(root,cfg);folder=root/cfg['output']
    target=folder/'verification.json'
    if target.exists(): raise ValueError('preserve transfer verification')
    report=json.loads((folder/'result.json').read_text())
    if report['protocol_sha256']!=sha256_file(protocol): raise ValueError('transfer protocol differs')
    manifest=json.loads((root/cfg['inputs']['manifest']['path']).read_text());rows=load(root,manifest)
    if cfg.get('training_episode_ids'):rows['train']=[r for r in rows['train'] if r['episode_id'] in cfg['training_episode_ids']]
    decisions=json.loads((root/cfg['inputs']['decisions']['path']).read_text())
    ds={s:decision_sets(v,decisions) for s,v in rows.items()}
    expected=[(c,s) for s in cfg['seeds'] for c in cfg['conditions']]
    if [(r['condition'],r['seed']) for r in report['trials']]!=expected: raise ValueError('transfer inventory differs')
    slices={}; checked=[]; vectors=0;selected=[]
    for trial in report['trials']:
        trial_folder=root/trial['path'];trial_folder=trial_folder.parent
        for name,expected_hash in trial.get('files_sha256',{}).items():
            if sha256_file(trial_folder/name)!=expected_hash:raise ValueError('saved training evidence changed')
        for field,hash_field in [('path','sha256'),('checkpoint_path','checkpoint_sha256')]:
            if sha256_file(root/trial[field])!=trial[hash_field]:raise ValueError('transfer model changed')
        curve=json.loads((trial_folder/'curve.json').read_text())
        best=min(curve,key=lambda v:(v['metrics']['dev']['teacher_kl'],v['step']))
        if trial['selected_step']!=best['step']: raise ValueError('earliest minimum selection differs')
        selected.append({'condition':trial['condition'],'seed':trial['seed'],'step':best['step'],
                         'last_step':curve[-1]['step'],'last_train_kl':curve[-1]['metrics']['train']['teacher_kl'],
                         'last_dev_kl':curve[-1]['metrics']['dev']['teacher_kl']})
        for split in ('train','dev'):
            with gzip.open(trial_folder/(split+'-predictions.json.gz'),'rt') as stream:saved=json.load(stream)
            if saved['ids']!=[r['id'] for r in rows[split]]:raise ValueError('prediction row order differs')
            actual=scores(rows[split],saved['probabilities'],ds[split])
            if actual!=trial[split]:raise ValueError('independent saved metric differs')
            vectors+=len(rows[split])
            if split=='dev':
                result={}
                for label,predicate in [('pieces-01-08',lambda r:sum(bool(x) for x in r['board'])<=8),
                                        ('pieces-09-12',lambda r:8<sum(bool(x) for x in r['board'])<=12),
                                        ('pieces-13-16',lambda r:sum(bool(x) for x in r['board'])>12),
                                        ('turn-17-63',lambda r:r['position']['ply']<64),
                                        ('turn-64-127',lambda r:64<=r['position']['ply']<128),
                                        ('turn-128plus',lambda r:r['position']['ply']>=128)]:
                    indices=[i for i,r in enumerate(rows[split]) if predicate(r)]
                    if indices:result[label]=scores([rows[split][i] for i in indices],[saved['probabilities'][i] for i in indices],[])['metrics']
                slices[trial['condition']+f'-seed{trial["seed"]}']=result
        checked.append(trial)
    if summarize(checked)!=report['summary']:raise ValueError('summary differs')
    support=defaultdict(set)
    for row in rows['train']:
        for i in extract_features(row,FEATURE_SCHEMA).active_ids:support[i].add(row['group_id'])
    dev_features=[extract_features(row,FEATURE_SCHEMA).active_ids for row in rows['dev']]
    coverage={'train_active_positions':sum(i<1008 for i in support),
              'dev_active_positions':len(set().union(*[set(ids) for ids in dev_features])),
              'dev_rows_any_unseen':sum(any(i not in support for i in ids) for ids in dev_features),
              'train_position_support_le2':sum(0<len(g)<=2 for i,g in support.items() if i<1008)}
    paired={}
    names=cfg['conditions']
    for a in names:
        for b in names:
            if a>=b:continue
            left=[r['dev']['metrics']['per_component'] for r in checked if r['condition']==a]
            right=[r['dev']['metrics']['per_component'] for r in checked if r['condition']==b]
            groups=set.intersection(*(set(v) for v in [*left,*right]))
            delta={g:float(np.mean([v[g]['teacher_kl'] for v in left])-np.mean([v[g]['teacher_kl'] for v in right])) for g in sorted(groups)}
            paired[a+' minus '+b]={'mean_difference':float(np.mean(list(delta.values()))),'component_differences':delta,
                                   'first_lower_components':sum(v<0 for v in delta.values()),'components':len(delta)}
    result={'result_sha256':sha256_file(folder/'result.json'),'probability_vectors':vectors,'trials':len(checked),
            'selected_and_last':selected,'dev_slices':slices,'paired_dev':paired,'feature_coverage':coverage,
            'metrics_recomputed':True,'training_repeated':False,'inference_repeated':False,'confirmation_opened':False}
    write_json(target,result);return result


def confirmation_diagnostic(root, protocol):
    """Describe observed confirmation shifts without selection or new inference."""
    cfg = committed_config(root, protocol)
    bindings(root, cfg)
    folder = root / cfg['output']
    output = folder / 'diagnostic.json'
    if output.exists():
        raise ValueError('preserve observed confirmation diagnostic')
    report = json.loads((folder / 'result.json').read_text())
    verification = json.loads((folder / 'verification.json').read_text())
    if (report['protocol_sha256'] != sha256_file(protocol)
            or verification['result_sha256'] != sha256_file(folder / 'result.json')
            or not verification['saved_metrics_recomputed']):
        raise ValueError('verified confirmation association differs')
    for name in ('rows', 'decisions'):
        if sha256_file(folder / (name + '.json')) != report[name + '_sha256']:
            raise ValueError('observed confirmation labels changed')
    rows = load(root, json.loads((root / cfg['inputs']['manifest']['path']).read_text()))
    rows['confirmation'] = [r for r in json.loads((folder / 'rows.json').read_text())
                            if not r['terminal']]
    freeze = json.loads((root / cfg['inputs']['freeze']['path']).read_text())
    for item in freeze['training_inputs']:
        if sha256_file(root / item['path']) != item['sha256']:
            raise ValueError('frozen training evidence changed')
    training = {}
    for item in freeze['training_inputs']:
        if item['path'].startswith('configs/'):
            config = json.loads((root / item['path']).read_text())
            prefix = (root / config['output']).name.removesuffix('-target')
            training[prefix] = config

    def weighted_mean(selected, values):
        grouped = defaultdict(lambda: [0., 0.])
        for row, value in zip(selected, values):
            grouped[row['group_id']][0] += row['weight'] * value
            grouped[row['group_id']][1] += row['weight']
        return float(np.mean([a / b for a, b in grouped.values()]))

    def profile(selected):
        counts = defaultdict(int)
        for row in selected:
            counts[str(int(np.argmax(row['target_wld'])))] += 1
        return {'rows': len(selected), 'components': len({r['group_id'] for r in selected}),
                'teacher_argmax_counts_wld': dict(counts),
                'mean_teacher_wld': [weighted_mean(selected, [r['target_wld'][i] for r in selected])
                                     for i in range(3)],
                'weighted_pieces_mass': [weighted_mean(selected, [
                    float(predicate(r)) for r in selected]) for predicate in (
                        lambda r: sum(bool(x) for x in r['board']) <= 8,
                        lambda r: 8 < sum(bool(x) for x in r['board']) <= 12,
                        lambda r: sum(bool(x) for x in r['board']) > 12)],
                'pieces_01_08': sum(sum(bool(x) for x in r['board']) <= 8 for r in selected),
                'pieces_09_12': sum(8 < sum(bool(x) for x in r['board']) <= 12 for r in selected),
                'pieces_13_16': sum(sum(bool(x) for x in r['board']) > 12 for r in selected),
                'context_minimum': np.min([r['common_globals'] for r in selected], axis=0).tolist(),
                'context_maximum': np.max([r['common_globals'] for r in selected], axis=0).tolist()}

    profiles = {split: profile(selected) for split, selected in rows.items()}
    support, coverage = {}, {}
    for prefix, config in training.items():
        identifiers = config.get('training_episode_ids')
        selected = [r for r in rows['train'] if not identifiers or r['episode_id'] in identifiers]
        support[prefix] = defaultdict(set)
        for row in selected:
            for feature in extract_features(row, FEATURE_SCHEMA).active_ids:
                support[prefix][feature].add(row['group_id'])
        coverage[prefix] = {'training_rows': len(selected),
                            'training_components': len({r['group_id'] for r in selected}),
                            'active_positions': len(support[prefix]),
                            'positions_support_le2': sum(len(v) <= 2 for v in support[prefix].values())}
        for split in ('dev', 'confirmation'):
            coverage[prefix][split + '_rows_any_unseen'] = sum(
                any(f not in support[prefix] for f in extract_features(r, FEATURE_SCHEMA).active_ids)
                for r in rows[split])

    trials, predictions = [], {}
    for trial in report['trials']:
        path = root / trial['prediction_path']
        if sha256_file(path) != trial['prediction_sha256']:
            raise ValueError('observed confirmation predictions changed')
        with gzip.open(path, 'rt') as stream:
            saved = json.load(stream)
        selected = rows['confirmation']
        if saved['ids'] != [r['id'] for r in selected]:
            raise ValueError('observed confirmation membership differs')
        probabilities = saved['probabilities']
        predictions[(trial['condition'], trial['seed'])] = probabilities
        prefix = trial['condition'].split('-')[0]
        predicates = {
            'pieces-01-08': lambda r: sum(bool(x) for x in r['board']) <= 8,
            'pieces-09-12': lambda r: 8 < sum(bool(x) for x in r['board']) <= 12,
            'pieces-13-16': lambda r: sum(bool(x) for x in r['board']) > 12,
            'turn-17-63': lambda r: r['position']['ply'] < 64,
            'turn-64-127': lambda r: 64 <= r['position']['ply'] < 128,
            'turn-128plus': lambda r: r['position']['ply'] >= 128,
            'any-unseen-position': lambda r: any(f not in support[prefix] for f in
                                                extract_features(r, FEATURE_SCHEMA).active_ids),
            'all-seen-positions': lambda r: all(f in support[prefix] for f in
                                               extract_features(r, FEATURE_SCHEMA).active_ids)}
        for i, name in enumerate(('teacher-win', 'teacher-loss', 'teacher-draw')):
            predicates[name] = lambda r, i=i: int(np.argmax(r['target_wld'])) == i
        slices = {}
        for name, predicate in predicates.items():
            indices = [i for i, row in enumerate(selected) if predicate(row)]
            if indices:
                sliced_rows = [selected[i] for i in indices]
                sliced_p = [probabilities[i] for i in indices]
                metrics = scores(sliced_rows, sliced_p, [])['metrics']
                slices[name] = {k: v for k, v in metrics.items() if k != 'per_component'}
        trials.append({'condition': trial['condition'], 'seed': trial['seed'], 'slices': slices,
                       'teacher_argmax_agreement': weighted_mean(selected, [
                           float(np.argmax(p) == np.argmax(r['target_wld']))
                           for r, p in zip(selected, probabilities)]),
                       'mean_predicted_wld': [weighted_mean(selected, [p[i] for p in probabilities])
                                              for i in range(3)]})
    paired = {}
    for prefix in training:
        left = [t for t in report['trials'] if t['condition'] == prefix + '-transfer']
        right = [t for t in report['trials'] if t['condition'] == prefix + '-scratch-f1']
        groups = sorted(left[0]['metrics']['per_component'])
        differences = {g: float(np.mean([t['metrics']['per_component'][g]['teacher_kl'] for t in left])
                                - np.mean([t['metrics']['per_component'][g]['teacher_kl'] for t in right]))
                       for g in groups}
        main = float(np.mean([t['metrics']['teacher_kl'] for t in left])
                     - np.mean([t['metrics']['teacher_kl'] for t in right]))
        if abs(main - np.mean(list(differences.values()))) > 1e-12:
            raise ValueError('component decomposition differs from verified main effect')
        worst = sorted(differences, key=differences.get, reverse=True)[:2]
        paired[prefix] = {'transfer_minus_scratch_kl': main, 'component_differences': differences,
                          'transfer_lower_components': sum(v < 0 for v in differences.values()),
                          'worst_two_components': worst,
                          'worst_two_net_difference_fraction': sum(differences[g] for g in worst) / sum(differences.values()),
                          'remaining_six_mean_difference': float(np.mean([v for g, v in differences.items() if g not in worst])),
                          'leave_one_component_out_mean_difference_range': [
                              float(min(np.mean([v for h, v in differences.items() if h != g]) for g in groups)),
                              float(max(np.mean([v for h, v in differences.items() if h != g]) for g in groups))]}
    additive = {}
    selected = rows['confirmation']
    masses = defaultdict(float)
    for row in selected:
        masses[row['group_id']] += row['weight']
    global_weights = [r['weight'] / masses[r['group_id']] / len(masses) for r in selected]
    for prefix in training:
        differences = []
        for i, row in enumerate(selected):
            q = np.asarray(row['target_wld'])
            losses = {}
            for condition in ('transfer', 'scratch-f1'):
                losses[condition] = float(np.mean([
                    -np.sum(q * np.log(np.maximum(predictions[(prefix + '-' + condition, seed)][i], 1e-12)))
                    for seed in cfg['seeds']]))
            differences.append(losses['transfer'] - losses['scratch-f1'])
        total = sum(w * v for w, v in zip(global_weights, differences))
        if abs(total - paired[prefix]['transfer_minus_scratch_kl']) > 1e-12:
            raise ValueError('additive global-weight decomposition differs')
        partitions = {
            'position_support': lambda r: 'unseen' if any(f not in support[prefix] for f in
                extract_features(r, FEATURE_SCHEMA).active_ids) else 'seen',
            'teacher_argmax': lambda r: ('win', 'loss', 'draw')[int(np.argmax(r['target_wld']))],
            'ply': lambda r: '17-63' if r['position']['ply'] < 64 else (
                '64-127' if r['position']['ply'] < 128 else '128plus')}
        additive[prefix] = {}
        for name, partition in partitions.items():
            groups = defaultdict(lambda: {'rows': 0, 'global_weight': 0., 'kl_difference_contribution': 0.})
            for row, weight, difference in zip(selected, global_weights, differences):
                group = groups[partition(row)]
                group['rows'] += 1
                group['global_weight'] += weight
                group['kl_difference_contribution'] += weight * difference
            if abs(sum(g['kl_difference_contribution'] for g in groups.values()) - total) > 1e-12:
                raise ValueError('partition contributions do not sum to main effect')
            additive[prefix][name] = dict(groups)
    examples = []
    for i, row in enumerate(selected):
        if row['id'] in ('mt2-p1-g5-t84', 'mt2-p2-g5-t118'):
            examples.append({'id': row['id'], 'teacher_wld': row['target_wld'], 'seed': 1729,
                             'transfer_wld': predictions[('full-transfer', 1729)][i],
                             'scratch_wld': predictions[('full-scratch-f1', 1729)][i]})
    result = {'schema': 'jungle-observed-transfer-diagnostic-v1',
              'protocol_sha256': sha256_file(protocol),
              'analysis_code_sha256': sha256_file(root / 'src/jungle_nnue/transfer_analysis.py'),
              'confirmation_result_sha256': sha256_file(folder / 'result.json'),
              'profiles': profiles, 'coverage': coverage, 'trials': trials, 'paired_confirmation': paired,
              'additive_global_weight_contributions': additive, 'illustrative_confident_errors': examples,
              'scope': 'post-observation description; slices do not establish causes or independent confirmation',
              'training_performed': False, 'inference_performed': False, 'selection_performed': False}
    write_json(output, result)
    return result
