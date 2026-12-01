"""One-time scoring of preassigned confirmation states after model freezing."""
from collections import Counter, defaultdict
import datetime
import gzip
import json
import subprocess
import time
from .data.development import sha256_file
from .data.standard_dataset import native_config, request
from .data.standard_training_inputs import load
from .data.standard_teacher_verification import check_pv
from .data.supervision_study import committed_config
from .engine.context import observation
from .engine.game import Game
from .engine.rules import Position, adjudicate
from .engine.teacher import native_state, write_json
from .engine.teacher_v2 import audit, batch, label
from .engine.verification import independent_moves, independent_outcome, independent_play
from .standard_evaluation import CONDITIONS, PortableEvaluator, teacher_scores, decision_scores


def bound_inputs(root, cfg):
    for item in cfg['inputs'].values():
        if sha256_file(root/item['path']) != item['sha256']:
            raise ValueError('confirmation input changed: '+item['path'])
    freeze = json.loads((root/cfg['inputs']['freeze']['path']).read_text())
    if freeze['schema'] != 'jungle-standard-teacher-frozen-models-v1' or freeze['confirmation_opened']:
        raise ValueError('unsupported or already-opened freeze')
    for item in freeze['models']:
        for field, hash_field in [('path', 'sha256'), ('checkpoint_path', 'checkpoint_sha256')]:
            if sha256_file(root/item[field]) != item[hash_field]:
                raise ValueError('frozen model asset changed')
    if len(freeze['models']) != 12:
        raise ValueError('all twelve models must be frozen')
    return freeze


def confirmed_rows(package, candidates, responses):
    assignments = package['split_plan']['assignments']; rows = []
    if len(candidates) != len({c['id'] for c in candidates}) or set(responses) != {c['id'] for c in candidates}:
        raise ValueError('confirmation response membership differs')
    for c in candidates:
        a = assignments[c['episode_id']]
        if a['role'] != 'confirmation':
            raise ValueError('non-confirmation candidate')
        p = Position.from_dict(c['position'])
        rows.append({**observation(p, check_terminal=False), 'id': c['id'], 'position': c['position'],
                     'episode_id': c['episode_id'], 'group_id': a['group_id'], 'sample_kind': c['kind'],
                     'parent_id': c['parent_id'], 'move': c['move'], 'target_wld': label(responses[c['id']]),
                     'terminal': adjudicate(p) is not None})
    selected = [r for r in rows if not r['terminal']]
    sizes = Counter((r['episode_id'], 'anchor' if r['sample_kind']=='anchor' else 'branch') for r in selected)
    components = Counter({r['episode_id']: r['group_id'] for r in selected}.values())
    for r in selected:
        category = 'anchor' if r['sample_kind']=='anchor' else 'branch'
        kinds = sum((r['episode_id'], k) in sizes for k in ('anchor', 'branch'))
        r['weight'] = 1/kinds/sizes[(r['episode_id'], category)]/components[r['group_id']]
    by_id = {r['id']: r for r in rows}; decisions = []
    for d in package['decisions']:
        if not all(i in by_id for i in d['children']):
            continue
        q = [by_id[i]['target_wld'] for i in d['children']]
        utilities = [w[1]-w[0] for w in q]
        decisions.append({**d, 'group_id': assignments[d['episode_id']]['group_id'],
                          'parent_utilities': utilities, 'gap': max(utilities)-min(utilities),
                          'all_children_nonterminal': all(not by_id[i]['terminal'] for i in d['children']),
                          'same_inventory': len({tuple(sorted(x for x in by_id[i]['position']['board'] if x)) for i in d['children']}) == 1})
    return rows, selected, decisions


def summary(trials):
    result = {}
    for name in CONDITIONS:
        rs = [r for r in trials if r['condition']==name]
        result[name] = {k: sum(r['metrics'][k] for r in rs)/len(rs)
                        for k in ('teacher_kl', 'teacher_cross_entropy', 'teacher_entropy', 'utility_mse')}
        result[name]['decisions'] = {k: sum(r['decisions'][k] for r in rs)/len(rs)
                                    for k in ('teacher_utility_regret', 'top_choice_accuracy', 'prediction_tie_fraction')
                                    if all(k in r['decisions'] for r in rs)}
    return result


def comparisons(trials):
    result = {}
    for first, second in [('f1-h64','presence-h64'), ('shared-h64','f1-h64'), ('shared-h64','capacity-f1-h72')]:
        for section, metric in [('metrics', 'teacher_kl'), ('decisions', 'teacher_utility_regret')]:
            left = [r[section]['per_component'] for r in trials if r['condition']==first]
            right = [r[section]['per_component'] for r in trials if r['condition']==second]
            groups = set.intersection(*(set(v) for v in [*left, *right]))
            differences = {g: sum(v[g][metric] for v in left)/len(left)-sum(v[g][metric] for v in right)/len(right) for g in sorted(groups)}
            result[first+' minus '+second+' / '+metric] = {'component_differences': differences,
                'mean_difference': sum(differences.values())/len(differences) if differences else None,
                'components': len(groups), 'inference': 'descriptive paired components only; no formal ranking or significance claim'}
    return result


def run(root, protocol):
    cfg = committed_config(root, protocol); freeze = bound_inputs(root, cfg)
    output = root/cfg['output']; output.mkdir(parents=True); started = time.perf_counter()
    package = json.loads((root/cfg['inputs']['package']['path']).read_text())
    candidates = json.loads((root/cfg['inputs']['structure']['path']).read_text())
    expected = [c for c in package['candidates'] if package['split_plan']['assignments'].get(c['episode_id'], {}).get('role')=='confirmation']
    if candidates != expected or len(candidates) != cfg['candidate_count']:
        raise ValueError('frozen confirmation candidate inventory differs')
    episodes = {e['id']: e for e in package['games']}
    requests = [request(c, episodes[c['episode_id']], 'root', cfg['visits']) for c in candidates]
    pilot = json.loads((root/cfg['inputs']['cost_pilot']['path']).read_text())
    n = sum(adjudicate(Position.from_dict(c['position'])) is None for c in candidates)
    overhead = 3*max(1., pilot['elapsed_seconds']-sum(c['root_seconds']+c['recommend_seconds'] for c in pilot['comparisons']))
    forecast = 2*pilot['root_max_seconds']*n+overhead
    write_json(output/'cost-gate.json', {'nonterminal': n, 'forecast_seconds': forecast, 'limit_seconds': cfg['teacher_seconds']})
    if forecast > cfg['teacher_seconds']:
        raise ValueError('confirmation teacher cost exceeds committed budget')
    native = native_config(root, cfg)
    batch_result, responses = batch(root, native, cfg['teacher_batch_name'], requests, cfg['teacher_seconds'])
    if not batch_result['complete']:
        raise ValueError('confirmation teacher batch incomplete; preserve failed transport')
    certified = {}; generated_turns = 0
    for ep in episodes.values():
        if package['split_plan']['assignments'].get(ep['id'], {}).get('role') != 'confirmation':
            continue
        state = ep['log']['initial']; states = [state]
        for move in ep['log']['moves']:
            state = independent_play(state, move['move']); states.append(state); generated_turns += 1
        if state != ep['log']['final'] or independent_outcome(state) != ep['log']['result']:
            raise ValueError('independent confirmation game differs')
        certified[ep['id']] = states
    history_turns = pv_halfmoves = 0
    for c, req, res in zip(candidates, requests, responses):
        audit(req, res)
        states = certified[c['episode_id']][:c['slot']+1]
        if c['kind'] != 'anchor':
            states = [*states, independent_play(states[-1], c['move'])]
        if states[-1] != c['position'] or len(res['replay']) != len(states)-1:
            raise ValueError('confirmation candidate trajectory differs')
        for before, after, move, native_row in zip(states, states[1:], req['moves'], res['replay']):
            if native_row != {'selected': native_state(Position.from_dict(before), move[0]), 'completed': native_state(Position.from_dict(after))}:
                raise ValueError('independent teacher replay differs')
            history_turns += 1
        end = states[-1]; outcome = independent_outcome(end)
        if res['moves'] != ([] if outcome else [list(m) for m in independent_moves(end)]) or res['winner'] != (outcome or {}).get('winner'):
            raise ValueError('confirmation complete move set or winner differs')
        for stage in res['search_stages']:
            for entry in stage['analysis']:
                check_pv(end, -1, entry['pv_halfmoves']); pv_halfmoves += len(entry['pv_halfmoves'])
    by_response = {r['id']: r for r in responses}
    all_rows, rows, decisions = confirmed_rows(package, candidates, by_response)
    write_json(output/'rows.json', all_rows); write_json(output/'decisions.json', decisions)
    trials = []
    for item in freeze['models']:
        model = PortableEvaluator(root, item, freeze['protocol_sha256'])
        probabilities = [model.model.predict(r) for r in rows]
        path = output/(item['condition']+'-seed'+str(item['seed'])+'.json.gz')
        with gzip.open(path, 'wt') as stream:
            json.dump({'ids': [r['id'] for r in rows], 'probabilities': probabilities}, stream)
        trials.append({'condition': item['condition'], 'seed': item['seed'], 'metrics': teacher_scores(rows, probabilities),
                       'decisions': decision_scores(rows, probabilities, decisions),
                       'prediction_path': path.relative_to(root).as_posix(), 'prediction_sha256': sha256_file(path)})
    manifest = json.loads((root/cfg['inputs']['manifest']['path']).read_text())
    training = load(root, manifest)['train']; mass = sum(r['weight'] for r in training)
    prior = [sum(r['weight']*r['target_wld'][k] for r in training)/mass for k in range(3)]
    baselines = {}
    for name, values in [('uniform',[1/3]*3), ('training_component_prior',prior)]:
        ps = [values]*len(rows)
        baselines[name] = {'wld': values, 'metrics': teacher_scores(rows, ps), 'decisions': decision_scores(rows, ps, decisions)}
    result = {'schema':'jungle-standard-confirmation-v1', 'protocol_path': protocol.relative_to(root).as_posix(),
              'protocol_sha256':sha256_file(protocol), 'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
              'freeze_sha256':cfg['inputs']['freeze']['sha256'], 'trials':trials,'summary':summary(trials),'comparisons':comparisons(trials),
              'baselines':baselines, 'rows':len(rows), 'terminal_rows_excluded':len(all_rows)-len(rows),
              'components':len({r['group_id'] for r in rows}), 'nonterminal_decisions':sum(d['all_children_nonterminal'] for d in decisions),
              'informative_decisions':sum(d['all_children_nonterminal'] and d['gap']>=.05 for d in decisions),
              'same_inventory_informative_decisions':sum(d['all_children_nonterminal'] and d['gap']>=.05 and d['same_inventory'] for d in decisions),
              'teacher_batch_path':native['output']+'/'+cfg['teacher_batch_name'], 'teacher_seconds':batch_result['elapsed_seconds'],
              'independent_audit':{'generated_turns':generated_turns,'teacher_history_turns':history_turns,'pv_halfmoves':pv_halfmoves,'complete_move_sets':len(responses)},
              'rows_sha256':sha256_file(output/'rows.json'),'decisions_sha256':sha256_file(output/'decisions.json'),
              'elapsed_seconds':time.perf_counter()-started,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'model_selection_performed':False,'training_performed':False}
    result['artifact_bytes'] = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())+sum(p.stat().st_size for p in (root/result['teacher_batch_path']).rglob('*') if p.is_file())
    if result['artifact_bytes'] > cfg['artifact_bytes']:
        raise ValueError('confirmation artifact budget exceeded')
    write_json(output/'result.json',result); return result


def verify(root, protocol, output):
    cfg = committed_config(root, protocol); bound_inputs(root, cfg)
    if output.exists():
        raise ValueError('preserve confirmation verification')
    folder = root/cfg['output']; report = json.loads((folder/'result.json').read_text())
    if report['protocol_sha256'] != sha256_file(protocol):
        raise ValueError('confirmation protocol changed')
    for name in ('rows','decisions'):
        if sha256_file(folder/(name+'.json')) != report[name+'_sha256']:
            raise ValueError('confirmation scored data changed')
    rows = [r for r in json.loads((folder/'rows.json').read_text()) if not r['terminal']]
    decisions = json.loads((folder/'decisions.json').read_text()); checked = []
    native_folder = root/report['teacher_batch_path']
    native_result = json.loads((native_folder/'result.json').read_text())
    for name, expected in native_result['transport_sha256'].items():
        if sha256_file(native_folder/name) != expected:
            raise ValueError('confirmation teacher transport changed')
    responses = {r['id']: r for r in map(json.loads, (native_folder/'responses.jsonl').read_text().splitlines())}
    for row in rows:
        response = responses[row['id']]; white = response['search_stages'][0]['values']['white_wld']
        expected = white if row['position']['side']==-1 else [white[1], white[0], white[2]]
        if row['target_wld'] != expected or response['winner'] is not None:
            raise ValueError('independent target perspective differs')
    for trial in report['trials']:
        path = root/trial['prediction_path']
        if sha256_file(path) != trial['prediction_sha256']:
            raise ValueError('confirmation predictions changed')
        with gzip.open(path, 'rt') as stream:
            saved = json.load(stream)
        if saved['ids'] != [r['id'] for r in rows]:
            raise ValueError('confirmation prediction membership differs')
        metric = teacher_scores(rows,saved['probabilities']); choice = decision_scores(rows,saved['probabilities'],decisions)
        if metric != trial['metrics'] or choice != trial['decisions']:
            raise ValueError('saved confirmation metric differs')
        checked.append(trial)
    if summary(checked) != report['summary'] or comparisons(checked) != report['comparisons']:
        raise ValueError('confirmation summary or paired differences differ')
    result = {'trials':len(checked),'probability_vectors':len(rows)*len(checked),'result_sha256':sha256_file(folder/'result.json'),
              'metrics_and_comparisons_recomputed':True,'model_inference_repeated':False,'training_performed':False}
    write_json(output,result); return result
