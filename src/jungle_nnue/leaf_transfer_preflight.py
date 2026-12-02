"""Metadata-only support, independent relation oracle and bounded cost gates."""
from collections import Counter, defaultdict
import gc
import json
import math
import resource
import sys
import time

import numpy as np
import torch

from .data.standard_dataset import inputs
from .data.supervision_study import committed_config, provenance
from .data.search_leaf_labels import selected_candidates
from .engine.context import observation
from .engine.rules import Position, adjudicate
from .engine.verification import independent_moves
from .engine.teacher import write_json
from .pikafish_transfer.features import extract, feature_dimensions
from .pikafish_transfer.geometry import relationship_edges, relation_key
from .pikafish_transfer.inference import numpy_probabilities
from .pikafish_transfer.model import TransferNetwork, tensors, parameter_count
from .pikafish_transfer.vocabulary import vocabulary
from .training import weighted_loss


def oracle_edges(board):
    """Enemy legal captures; friendly occupied geometry via equal-rank target."""
    edges = set()
    for side in (1, -1):
        p = {'board': list(board), 'side': side}
        for s, t in independent_moves(p):
            if board[t] * side < 0:
                edges.add(relation_key(board[s], s, board[t], t))
        for s, attacker in enumerate(board):
            if attacker * side <= 0:
                continue
            for t, target in enumerate(board):
                if s == t or target * side <= 0:
                    continue
                # Oracle intentionally ignores actual friendly victim rank.
                # This is occupied geometry, never a promised recapture.
                altered = list(board); altered[t] = -attacker
                if (s, t) in independent_moves({'board': altered, 'side': side}):
                    edges.add(relation_key(attacker, s, target, t))
    return edges


def spread(rows, count):
    return [rows[i] for i in dict.fromkeys(round(x) for x in np.linspace(0, len(rows)-1, min(count, len(rows))))]


def support(train, dev, spec):
    groups = defaultdict(set); active_dev = []
    maximum = 0
    for row in train:
        f = extract(row, spec); maximum = max(maximum, *(len(v) for v in f.views))
        for i in set().union(*map(set, f.views)):
            groups[i].add(row['group_id'])
    for row in dev:
        f = extract(row, spec)
        active_dev.append(set().union(*map(set, f.views)))
    sizes = Counter(r['group_id'] for r in dev)
    table = vocabulary('both'); result = {}
    for name, ids in (('P', set(range(1008))),
                      ('T-enemy', {1008+i for i, k in enumerate(table.keys) if k[0] != k[3]}),
                      ('T-friendly', {1008+i for i, k in enumerate(table.keys) if k[0] == k[3]})):
        used = {i for i in ids if groups[i]}; seen_dev = set().union(*(v & ids for v in active_dev))
        unseen = seen_dev - used
        result[name] = {'vocabulary': len(ids), 'train_active': len(used), 'dev_active': len(seen_dev),
            'dev_unseen_ids': sorted(unseen),
            'train_component_support_histogram': dict(Counter(len(groups[i]) for i in used)),
            'dev_component_equal_any_unseen': sum(1/len(sizes)/sizes[r['group_id']] for r, v in zip(dev, active_dev) if v & unseen)}
    return {'features': result, 'max_train_active_per_view': maximum, 'train_rows': len(train),
            'train_components': len({r['group_id'] for r in train}), 'dev_rows': len(dev), 'dev_components': len(sizes)}


def cost(rows, spec, ntrain, ndev, max_active, deadline):
    gc.collect(); torch.set_num_threads(2)
    start = time.perf_counter(); model = TransferNetwork(spec, seed=1729)
    data = tensors([{**r, 'target_wld': [1/3]*3, 'weight': 1.} for r in rows], spec)
    ids, mask, ctx = data[0]
    if ids.shape[-1] < max_active:
        width = max_active-ids.shape[-1]
        data = ((torch.nn.functional.pad(ids, (0,width)), torch.nn.functional.pad(mask, (0,width)), ctx), *data[1:])
    with torch.no_grad():
        tick = time.perf_counter(); actual = model(*data[0]).softmax(1).numpy(); forward = time.perf_counter()-tick
    expected = numpy_probabilities(model, data[0]); error = float(np.abs(expected-actual).max())
    if error > 1e-5:
        raise ValueError('cost probe independent initial predictions differ')
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    tick = time.perf_counter(); opt.zero_grad(set_to_none=True)
    loss = weighted_loss(model(*data[0]), data[1], data[2], batch_mean=True)
    loss.backward(); opt.step(); step = time.perf_counter()-tick
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    # Conservatively extrapolate cold optimizer step plus eleven full evaluations.
    projection = 64*math.ceil(ntrain/64)*step + 11*math.ceil((ntrain+ndev)/64)*forward
    result = {'spec': spec, 'parameters': parameter_count(spec), 'single_cold_adam_seconds': step,
        'forward64_seconds': forward, 'projected_trajectory_seconds': projection,
        'process_peak_bytes_conservative': peak, 'independent_initial_error': error,
        'probe_rows': len(rows), 'padded_width': data[0][0].shape[-1], 'elapsed_seconds': time.perf_counter()-start,
        'formal_trajectory': False, 'targets': 'uniform dummy values; timing only; discarded weights'}
    del opt, model, data, expected, actual
    if time.perf_counter() > deadline:
        raise TimeoutError('preflight cost budget exceeded')
    return result


def run(root, protocol):
    cfg = committed_config(root, protocol); inputs(root, cfg)
    out = root/cfg['output']; out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter(); deadline = start+cfg['limits']['seconds']
    package = json.loads((root/cfg['inputs']['package']['path']).read_text())
    manifest = json.loads((root/cfg['inputs']['old_manifest']['path']).read_text())
    old_item = manifest['splits']['train']
    from .data.development import sha256_file
    if sha256_file(root/old_item['path']) != old_item['sha256']:
        raise ValueError('old TRAIN binding differs')
    old = [json.loads(line) for line in (root/old_item['path']).read_text().splitlines()]
    levels = json.loads((root/cfg['inputs']['old_levels']['path']).read_text())
    old = [r for r in old if r['group_id'] in levels['C'] and adjudicate(Position.from_dict(r['position'])) is None]
    if len(old) != 5750:
        raise ValueError('old C TRAIN count differs')
    new = []
    for c in selected_candidates(package):
        p = Position.from_dict(c['position'])
        if adjudicate(p) is None:
            new.append({**observation(p, check_terminal=False), 'id': c['id'], 'position': c['position'],
                'group_id': package['split_plan']['assignments'][c['episode_id']]['group_id'],
                'split': package['split_plan']['assignments'][c['episode_id']]['role'], 'arm': c['arm']})
    dev = [r for r in new if r['split']=='dev']
    arms = {a: old+[r for r in new if r['split']=='train' and r['arm']==a] for a in ('O','L')}
    spec = {'hidden':128, 'relations':'both', 'mirror':True}
    supports = {a: support(rs, dev, spec) for a, rs in arms.items()}
    oracle = []
    for row in spread(new, cfg['oracle_rows']):
        expected = oracle_edges(row['board']); actual = set(relationship_edges(row['board']))
        if expected != actual:
            raise ValueError('independent occupied relationship mismatch: '+row['id'])
        oracle.append({'id':row['id'], 'edges':len(actual)})
    sample = spread(arms['L'],64); max_active = max(s['max_train_active_per_view'] for s in supports.values())
    probes=[]
    for name, s in (('P-complete', {'hidden':128,'relations':'none','mirror':True}),
                    ('PT-complete', spec), ('CAP-matched', {'hidden':3592,'relations':'none','mirror':True})):
        width = max_active if s['relations']=='both' else 16
        probes.append({'condition':name, **cost(sample,s,len(arms['L']),len(dev),width,deadline)})
    cap = probes[-1]; bracket = cap['projected_trajectory_seconds']>900 or cap['process_peak_bytes_conservative']>8000000000
    if bracket:
        probes.append({'condition':'CAP-bracket', **cost(sample,{'hidden':256,'relations':'none','mirror':True},len(arms['L']),len(dev),16,deadline)})
    result = {**provenance(root,protocol), 'passed':True, 'support':supports, 'oracle_rows':oracle,
        'oracle_semantics':'all-target independent enemy legal moves; friendly target replaced by enemy of attacker rank, preserving blockers and occupied-water restrictions',
        'cost_probes':probes, 'capacity_hidden':256 if bracket else 3592,
        'capacity_kind':'capacity-bracket' if bracket else 'near-total-parameter-control',
        'selection_before_dev_metrics':True, 'confirmation_opened':False, 'elapsed_seconds':time.perf_counter()-start}
    result['code_sha256'].update({p.relative_to(root).as_posix():sha256_file(p) for p in (root/'src/jungle_nnue/pikafish_transfer').glob('*.py')})
    write_json(out/'result.json',result)
    return {k:result[k] for k in ('passed','capacity_hidden','capacity_kind','elapsed_seconds')}
