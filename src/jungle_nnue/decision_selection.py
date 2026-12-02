"""Frozen C trajectories: probability versus KL-constrained decision selection."""
from collections import defaultdict, Counter
import gzip
import json
import time

import numpy as np
import torch

from .data.development import sha256_file
from .data.standard_training_inputs import load
from .data.supervision_study import committed_config, provenance
from .engine.teacher import write_json
from .inference import CPUModel
from .method_transfer import bindings, decision_sets, scores
from .scale_training import fit_epochs
from .standard_training import initialize, export_core, SPECS
from .supervision_training import digest_state, numpy_probabilities
from .training import tensors, export_model


def candidate_subset(rows, decisions):
    by_id = {r['id']: r for r in rows}
    result = []
    for d in decisions:
        ids = [i for i in d['children'] if i in by_id and by_id[i]['sample_kind'] != 'teacher-recommendation']
        if len(ids) < 2:
            continue
        truth = [by_id[i]['target_wld'][1] - by_id[i]['target_wld'][0] for i in ids]
        result.append({**d, 'children': ids, 'parent_utilities': truth, 'gap': max(truth)-min(truth),
                       'all_children_nonterminal': d['all_children_nonterminal'] and all(not by_id[i].get('terminal', False) for i in ids),
                       'same_inventory': len({tuple(sorted(v for v in by_id[i]['position']['board'] if v)) for i in ids}) == 1})
    return result


def pair_scores(rows, p, decisions):
    by_id = {r['id']: v for r, v in zip(rows, p)}
    groups = defaultdict(list); pairs = 0
    for d in decisions:
        if not d['all_children_nonterminal'] or not d['same_inventory']:
            continue
        values = []
        for i, first in enumerate(d['children']):
            for j in range(i+1, len(d['children'])):
                second = d['children'][j]
                delta = d['parent_utilities'][i]-d['parent_utilities'][j]
                if abs(delta) < .05 or first not in by_id or second not in by_id:
                    continue
                a, b = by_id[first], by_id[second]; predicted = (a[1]-a[0])-(b[1]-b[0])
                values.append(.5 if abs(predicted) <= 1e-8 else float(delta*predicted > 0))
        if values:
            groups[d['group_id']].append(sum(values)/len(values)); pairs += len(values)
    component = {g: sum(v)/len(v) for g, v in groups.items()}
    return {'pairs': pairs, 'decision_groups': sum(map(len, groups.values())), 'components': len(component),
            'accuracy': sum(component.values())/len(component) if component else None, 'per_component': component}


def evaluate(rows, p, decisions):
    result = scores(rows, p, decisions)
    result['pairwise'] = pair_scores(rows, p, decisions)
    result['natural_same_inventory'] = scores(rows, p, candidate_subset(rows, decisions))['same_inventory_decisions']
    return result


def select(curve, kl_allowance=.03, tolerance=1e-8):
    p = min(curve, key=lambda r: (r['dev']['metrics']['teacher_kl'], r['epoch']))
    eligible = [r for r in curve if r['dev']['metrics']['teacher_kl'] <= p['dev']['metrics']['teacher_kl']+kl_allowance]
    if not all('teacher_utility_regret' in r['dev']['same_inventory_decisions'] for r in eligible):
        raise ValueError('no informative developer decision support')
    minimum = min(r['dev']['same_inventory_decisions']['teacher_utility_regret'] for r in eligible)
    r = min((x for x in eligible if x['dev']['same_inventory_decisions']['teacher_utility_regret'] <= minimum+tolerance),
            key=lambda x: x['epoch'])
    return p, r


def bootstrap_gate(curves, cfg):
    selected = [select(c, cfg['kl_allowance']) for c in curves]
    deltas = [r['dev']['same_inventory_decisions']['teacher_utility_regret']-p['dev']['same_inventory_decisions']['teacher_utility_regret'] for p, r in selected]
    groups = sorted(selected[0][0]['dev']['same_inventory_decisions']['per_component'])
    values = np.asarray([[r['dev']['same_inventory_decisions']['per_component'][g]['teacher_utility_regret']-
                          p['dev']['same_inventory_decisions']['per_component'][g]['teacher_utility_regret'] for g in groups]
                         for p, r in selected]).mean(0)
    rng = np.random.default_rng(cfg['bootstrap_seed']); samples = rng.integers(len(groups), size=(cfg['bootstrap_samples'], len(groups)))
    draws = values[samples].mean(1); frequency = float((draws < 0).mean())
    stability = []; oob_values = []
    all_groups = sorted(curves[0][0]['dev']['metrics']['per_component'])
    # Joint component resampling preserves the relation between probability and ranking.
    joint = rng.integers(len(all_groups), size=(cfg['bootstrap_samples'], len(all_groups)))
    counts = np.asarray([np.bincount(row, minlength=len(all_groups)) for row in joint])
    rank_indices = [all_groups.index(g) for g in groups]
    rank_counts = counts[:, rank_indices]; valid = rank_counts.sum(1)>0
    for curve in curves:
        kl = np.asarray([[c['dev']['metrics']['per_component'][g]['teacher_kl'] for g in all_groups] for c in curve])
        regret = np.asarray([[c['dev']['same_inventory_decisions']['per_component'][g]['teacher_utility_regret'] for g in groups] for c in curve])
        kl_draws = kl @ counts.T / len(all_groups)
        regret_draws = regret @ rank_counts.T / np.maximum(rank_counts.sum(1),1)
        p_counts = Counter(); r_counts = Counter()
        per_draw = []; same = 0; heldout = []
        for k in range(cfg['bootstrap_samples']):
            if not valid[k]:
                per_draw.append(None); continue
            p = int(kl_draws[:, k].argmin()); eligible = np.flatnonzero(kl_draws[:, k] <= kl_draws[p, k]+cfg['kl_allowance'])
            best = min(regret_draws[i, k] for i in eligible)
            r = next(i for i in eligible if regret_draws[i, k] <= best+1e-8)
            p_counts[str(curve[p]['epoch'])] += 1; r_counts[str(curve[r]['epoch'])] += 1
            same += int(p==r); omitted = np.flatnonzero(rank_counts[k]==0)
            per_draw.append(float((regret[r,omitted]-regret[p,omitted]).mean()) if len(omitted) else None)
        oob_values.append(per_draw)
        for gindex,g in enumerate(groups):
            remaining = [i for i in range(len(all_groups)) if all_groups[i]!=g]
            kls = kl[:,remaining].mean(1); pp = int(kls.argmin())
            rrmean = np.delete(regret,gindex,axis=1).mean(1); eligible = np.flatnonzero(kls<=kls[pp]+cfg['kl_allowance'])
            best = min(rrmean[i] for i in eligible); rr = next(i for i in eligible if rrmean[i]<=best+1e-8)
            heldout.append({'component':g,'P_epoch':curve[pp]['epoch'],'R_epoch':curve[rr]['epoch'],
                            'heldout_regret_difference':float(regret[rr,gindex]-regret[pp,gindex])})
        stability.append({'P_counts': dict(p_counts), 'R_counts': dict(r_counts),
                          'R_equals_P_fraction':same/int(valid.sum()),'leave_one_component_out':heldout,
                          'note': 'joint component resampling reselects P/R; out-of-bag values are development sensitivity only'})
    oob = [float(np.mean([values[k] for values in oob_values])) for k in range(cfg['bootstrap_samples']) if all(values[k] is not None for values in oob_values)]
    oob_frequency = sum(x<0 for x in oob)/len(oob) if oob else 0.
    passed = float(np.mean(deltas)) <= -cfg['minimum_regret_improvement'] and sum(x < 0 for x in deltas) >= 2 and oob_frequency >= cfg['minimum_bootstrap_improvement_frequency']
    return {'passed': bool(passed), 'seed_differences': deltas, 'mean_regret_difference': float(np.mean(deltas)),
            'components': len(groups), 'bootstrap_improvement_frequency': frequency,'out_of_bag_valid_draws':len(oob),
            'out_of_bag_improvement_frequency':oob_frequency,'out_of_bag_mean_difference':float(np.mean(oob)) if oob else None,
            'descriptive_95_interval': np.quantile(draws, [.025,.975]).tolist(), 'selection_stability': stability,
            'selection_bias_acknowledged': True}


def run(root, protocol):
    cfg = committed_config(root, protocol); bindings(root, cfg)
    if cfg['spec'] != SPECS['f1-h64']:
        raise ValueError('fixed F1-H64 required')
    manifest = json.loads((root/cfg['inputs']['manifest']['path']).read_text()); rows = load(root, manifest)
    levels = json.loads((root/cfg['inputs']['levels']['path']).read_text())
    rows['train'] = [r for r in rows['train'] if r['group_id'] in levels['C']]
    if len(rows['train']) != 5750:
        raise ValueError('C training membership changed')
    ds = json.loads((root/cfg['inputs']['decisions']['path']).read_text())
    decisions = {s: decision_sets(rs, ds) for s, rs in rows.items()}
    original = json.loads((root/cfg['inputs']['original_training']['path']).read_text())
    output = root/cfg['output']; output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    started = time.perf_counter(); deadline = started+cfg['limits']['seconds']; trials = []; curves = []
    data = {s: tensors(rs, cfg['spec']['schema']) for s, rs in rows.items()}
    for seed in cfg['seeds']:
        model = initialize('f1-h64', seed); initial = digest_state(model); curve = []
        folder = output/f'seed{seed}'; folder.mkdir(); old = next(t for t in original['trials'] if t['level']=='C' and t['seed']==seed)
        def observe(epoch, steps, seen):
            if time.perf_counter() > deadline:
                raise TimeoutError('C replay training deadline')
            model.eval(); entry = {'epoch': epoch, 'step': steps, 'samples_seen': seen}
            with torch.no_grad():
                for split in ('train', 'dev'):
                    p = model(*data[split][0]).softmax(1).numpy().astype(np.float64)
                    entry[split] = evaluate(rows[split], p, decisions[split])
                    with gzip.open(folder/f'epoch{epoch}-{split}.json.gz', 'wt') as stream:
                        json.dump({'ids': [r['id'] for r in rows[split]], 'probabilities': p.tolist()}, stream)
            state_hash = digest_state(model)
            cp_path = folder/f'epoch{epoch}.pt'
            torch.save({'schema':'jungle-decision-checkpoint-v1', 'spec':cfg['spec'], 'seed':seed, 'epoch':epoch, 'step':steps,
                        'model':model.state_dict(), 'protocol_sha256':sha256_file(protocol)}, cp_path)
            entry.update(state_sha256=state_hash, checkpoint_path=cp_path.relative_to(root).as_posix(), checkpoint_sha256=sha256_file(cp_path))
            curve.append(entry); write_json(folder/'curve.json', curve)
        account = fit_epochs(model, data['train'], [r['group_id'] for r in rows['train']], cfg['training'], seed, observe)
        p, r = select(curve, cfg['selection']['kl_allowance'])
        if (initial != old['initial_sha256'] or account['order_sha256'] != old['order_sha256'] or p['epoch'] != old['selected_epoch']
                or p['state_sha256'] != old['selected_sha256'] or account['steps'] != old['optimization_steps_this_run']):
            raise ValueError('original C trajectory not reproduced; prohibit confirmation')
        for name, point in [('P', p), ('R', r)]:
            model.load_state_dict(torch.load(root/point['checkpoint_path'], map_location='cpu', weights_only=True)['model']); model.eval()
            condition = 'C-'+name; path = folder/(name+'-model.json')
            export_model(path, export_core(model), {'condition':condition,'seed':seed,'step':point['step'],'protocol_sha256':sha256_file(protocol)})
            portable = CPUModel(json.loads(path.read_text())); error = 0.
            for split in ('train','dev'):
                expected = numpy_probabilities(model, data[split][0])
                error = max(error, float(np.max(np.abs(expected-np.asarray([portable.predict(row) for row in rows[split]])))))
            if error > 1e-10:
                raise ValueError('portable selected prediction mismatch')
            trials.append({'condition':condition,'seed':seed,'selected_epoch':point['epoch'],'selected_step':point['step'],
                           'path':path.relative_to(root).as_posix(),'sha256':sha256_file(path),
                           'checkpoint_path':point['checkpoint_path'],'checkpoint_sha256':point['checkpoint_sha256'],
                           'protocol_sha256':sha256_file(protocol),'selected_sha256':point['state_sha256'],
                           'parameters':sum(v.numel() for v in model.parameters()), 'train':point['train'],'dev':point['dev'],'portable_error':error})
        curves.append(curve)
        print('C replay',seed,'P',p['epoch'],'R',r['epoch'],'regret difference',r['dev']['same_inventory_decisions']['teacher_utility_regret']-p['dev']['same_inventory_decisions']['teacher_utility_regret'],flush=True)
    gate = bootstrap_gate(curves, cfg['selection'])
    report = {**provenance(root, protocol), 'schema':'jungle-decision-selection-result-v1','trials':trials,'gate':gate,
              'original_C_reproduced':True,'training_rows':len(rows['train']),'dev_rows':len(rows['dev']),
              'optimization_steps':sum(c[-1]['step'] for c in curves),'confirmation_opened':False,'elapsed_seconds':time.perf_counter()-started}
    report['artifact_bytes'] = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    if report['artifact_bytes'] > cfg['limits']['artifact_bytes']:
        raise ValueError('training storage budget exceeded')
    write_json(output/'result.json',report); return report


def verify(root, protocol):
    cfg = committed_config(root, protocol); bindings(root, cfg); output = root/cfg['output']
    if (output/'verification.json').exists():
        raise ValueError('preserve verification')
    report = json.loads((output/'result.json').read_text()); curves = []
    manifest = json.loads((root/cfg['inputs']['manifest']['path']).read_text()); rows = load(root, manifest)
    levels = json.loads((root/cfg['inputs']['levels']['path']).read_text()); rows['train'] = [r for r in rows['train'] if r['group_id'] in levels['C']]
    ds = json.loads((root/cfg['inputs']['decisions']['path']).read_text()); count = 0
    for seed in cfg['seeds']:
        folder = output/f'seed{seed}'; curve = json.loads((folder/'curve.json').read_text()); curves.append(curve)
        if [c['epoch'] for c in curve] != cfg['training']['epochs']:
            raise ValueError('checkpoint inventory changed')
        for point in curve:
            if sha256_file(root/point['checkpoint_path']) != point['checkpoint_sha256']:
                raise ValueError('checkpoint changed')
            for split in ('train','dev'):
                with gzip.open(folder/f"epoch{point['epoch']}-{split}.json.gz",'rt') as stream:
                    saved = json.load(stream)
                if saved['ids'] != [r['id'] for r in rows[split]] or evaluate(rows[split], saved['probabilities'], decision_sets(rows[split],ds)) != point[split]:
                    raise ValueError('saved curve metrics changed')
                count += len(rows[split])
        for name, selected in zip(('P','R'),select(curve,cfg['selection']['kl_allowance'])):
            trial = next(r for r in report['trials'] if r['seed']==seed and r['condition']=='C-'+name)
            if trial['selected_epoch'] != selected['epoch'] or sha256_file(root/trial['path']) != trial['sha256']:
                raise ValueError('selection/export changed')
    if bootstrap_gate(curves,cfg['selection']) != report['gate']:
        raise ValueError('gate recomputation differs')
    result = {'passed':True,'saved_probability_vectors':count,'checkpoints':33,'optimization_repeated':False,
              'result_sha256':sha256_file(output/'result.json')}
    write_json(output/'verification.json',result); return result
