"""Standard-reachable branch pilot; fixed native labels, no training or splits."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import statistics
import subprocess
import time

from .development import sha256_file
from .grouping import GameGroups
from .supervision_study import committed_config
from ..engine.evaluation import handcrafted
from ..engine.game import Game, position_hash
from ..engine.rules import adjudicate, initial_position, legal_moves
from ..engine.search import MATE, search
from ..engine.teacher import audit_response, checked_sources, write_json
from ..engine.verification import digest


def provenance(root, protocol):
    paths = [Path(__file__), Path(__file__).with_name('standard_teacher_verification.py')]
    paths += [root/p for p in ('engine/teacher_bridge.cpp', 'src/jungle_nnue/captures.py',
                              'src/jungle_nnue/data/grouping.py', 'src/jungle_nnue/data/development.py',
                              'src/jungle_nnue/data/supervision_study.py')]
    paths += sorted((root/'src/jungle_nnue/engine').glob('*.py'))
    return {'git_head': subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
            'protocol_path': protocol.resolve().relative_to(root.resolve()).as_posix(),
            'protocol_sha256': sha256_file(protocol), 'date_utc': datetime.now(timezone.utc).isoformat(),
            'code_sha256': {p.relative_to(root).as_posix():sha256_file(p) for p in paths}}


def board_family(p):
    board = p['board']
    mirror = [v for y in range(9) for v in board[y*7:(y+1)*7][::-1]]
    return digest({'board':min(board,mirror),'side':p['side']})


def coverage(package):
    paths = package['paths']; candidates = package['candidates']
    sampled = [c['position'] for c in candidates]
    full, post = GameGroups(), GameGroups()
    repeats = 0
    for path in paths:
        states = [p.to_dict() for p in Game.replay(path['log']).positions]
        repeats += len(states)-len({digest({'board':p['board'],'side':p['side']}) for p in states})
        for p in states:
            full.add(path['id'],board_family(p))
            if p['ply'] >= package['generation']['diagnostic_prefix_cut']:
                post.add(path['id'],board_family(p))
    prefix = []
    for i,a in enumerate(paths):
        for b in paths[i+1:]:
            n = 0
            for x,y in zip(a['log']['moves'],b['log']['moves']):
                if x['move'] != y['move']: break
                n += 1
            prefix.append({'a':a['id'],'b':b['id'],'shared_complete_turns':n})
    branch_graph = GameGroups()
    for c in candidates:
        for p in Game.replay(c['history']).positions:
            branch_graph.add(c['id'],board_family(p.to_dict()))
    return {'paths':len(paths),'candidate_rows':len(candidates),
            'unique_complete_states':len({digest(p) for p in sampled}),
            'unique_board_side':len({digest({'board':p['board'],'side':p['side']}) for p in sampled}),
            'unique_mirror_board_side_families':len({board_family(p) for p in sampled}),
            'side_counts':dict(Counter(str(p['side']) for p in sampled)),
            'piece_counts':dict(sorted(Counter(str(sum(v!=0 for v in p['board'])) for p in sampled).items())),
            'ply_counts':dict(sorted(Counter(str(p['ply']) for p in sampled).items())),
            'policy_counts':dict(Counter(c['policy'] for c in candidates)),
            'terminal_counts':dict(Counter(c['history']['result']['reason'] for c in candidates if c['history']['result'])),
            'no_capture_range':[min(p['no_capture'] for p in sampled),max(p['no_capture'] for p in sampled)],
            'trajectory_board_side_repeats':repeats,'shared_prefixes':prefix,
            'all_history_components':full.report(),'sample_branch_components':branch_graph.report(),
            'after_prefix_components_diagnostic_only':post.report(),'split_created':False}


def generate_package(cfg):
    recipe = cfg['generation']; paths = []; candidates = []
    deadline = time.perf_counter()+cfg['limits']['generation_seconds']
    def add(identifier,game,policy,path_id,kind,parent=None):
        log = game.to_dict()
        candidates.append({'id':identifier,'path_id':path_id,'policy':policy,'kind':kind,
                           'parent_id':parent,'position':log['final'],
                           'position_sha256':position_hash(game.position),'history':log})
    add('standard',Game(initial_position()),'standard',None,'initial')
    for index,policy in enumerate(recipe['policies']):
        rng = random.Random(recipe['seed']+index)
        game = Game(initial_position()); turns = []
        while game.position.ply < recipe['max_plies'] and adjudicate(game.position) is None:
            if time.perf_counter() >= deadline: raise ValueError('generation time budget exceeded')
            p = game.position; moves = legal_moves(p); value = None
            if policy == 'random' or rng.random() < recipe['epsilon']:
                chosen = rng.choice(moves); action = 'random'
            elif policy == 'hand-epsilon':
                s = search(p,handcrafted,max_depth=2,max_nodes=recipe['search_nodes'])
                if s.completed_depth != 2 and not (s.stop_reason=='proven_win' and s.value>=MATE-2):
                    raise ValueError('generation requires complete two-ply search')
                chosen = s.move; action = 'hand-depth2'; value = s.to_dict()
            else: raise ValueError('unsupported generation policy')
            turns.append({'action':action,'search':value}); game.push(chosen)
        path_id = f'path{index}-{policy}'
        paths.append({'id':path_id,'policy':policy,'seed':recipe['seed']+index,'log':game.to_dict(),'turns':turns})
        slots = sorted({s for s in recipe['sample_plies'] if s<=game.position.ply}|{game.position.ply})
        for slot in slots:
            anchor = Game(game.positions[0])
            for m in game.moves[:slot]: anchor.push(m)
            identifier = f'{path_id}-ply{slot}'
            add(identifier,anchor,policy,path_id,'anchor')
            if adjudicate(anchor.position) is not None: continue
            choices = [m for m in legal_moves(anchor.position) if slot==len(game.moves) or m!=game.moves[slot]]
            branch_rng = random.Random(recipe['seed']+10000*(index+1)+slot)
            for j,m in enumerate(branch_rng.sample(choices,min(recipe['alternatives'],len(choices)))):
                branch = Game.replay(anchor.to_dict()); branch.push(m)
                add(identifier+f'-alt{j}',branch,policy,path_id,'alternative',identifier)
    package = {'schema':'jungle-standard-branches-v1','generation':recipe,'paths':paths,'candidates':candidates}
    package['coverage'] = coverage(package)
    return package


def unique_cases(package):
    cases = []; seen = set()
    for c in package['candidates']:
        if c['position_sha256'] in seen: continue
        seen.add(c['position_sha256']); cases.append(c)
    return cases


def probe_cases(package):
    selected = []
    for path_index in (0,3):
        anchors = [c for c in unique_cases(package) if c['path_id']==package['paths'][path_index]['id'] and c['kind']=='anchor']
        for ply in (16,64,128):
            c = min(anchors,key=lambda c:(abs(c['position']['ply']-ply),c['id']))
            if c['id'] not in {s['id'] for s in selected}: selected.append(c)
    for c in unique_cases(package):
        if len(selected)>=6: break
        if c['id'] not in {s['id'] for s in selected}: selected.append(c)
    return selected


def request(c,visits):
    return {'id':c['id']+f'@{visits}','initial':c['history']['initial'],
            'moves':[r['move'] for r in c['history']['moves']],'visits':visits}


def assets(root,cfg):
    if cfg.get('backend') == 'cuda':
        from ..engine.teacher_cuda import assets as cuda_assets
        return cuda_assets(root, cfg)
    checked_sources(root,cfg)
    asset = cfg['assets']; path = root/asset['path']
    if sha256_file(path)!=asset['sha256']: raise ValueError('teacher asset manifest changed')
    manifest = json.loads(path.read_text()); base = path.parent
    checks = [(root/manifest['build']['binary'],manifest['build']['sha256']),
              (root/'engine/teacher_bridge.cpp',manifest['build']['bridge_sha256']),
              (base/'b10c384nbt.bin.gz',manifest['model_sha256']),
              (base/'opencl-default-fp32.txt',manifest['tuner_sha256'])]
    for p,expected in checks:
        if sha256_file(p)!=expected: raise ValueError('teacher frozen asset changed: '+str(p))
    return manifest,base


def native_command(root, cfg, binary, folder):
    _, base = assets(root, cfg)
    tuner = '' if cfg.get('backend') == 'cuda' else str(base / 'opencl-default-fp32.txt')
    return [str(binary), '--gpu', str(base / 'b10c384nbt.bin.gz'),
            tuner, str(folder / 'local-cache')]


def run_native(root,cfg,folder,requests,seconds):
    """Preserve failing requests; restart remaining tail, never invent a board move."""
    manifest,base = assets(root,cfg)
    folder.mkdir(); write_json(folder/'requests.json',requests)
    command = native_command(root, cfg, root / manifest['build']['binary'], folder)
    start = time.perf_counter(); pending = list(requests); records = []; attempts = []
    while pending and len(attempts)<cfg['limits']['max_processes']:
        remain = seconds-(time.perf_counter()-start)
        if remain <= 0: break
        prefix = folder/f'attempt{len(attempts)}'
        payload = ''.join(json.dumps(r,separators=(',',':'))+'\n' for r in pending)
        prefix.with_suffix('.requests.jsonl').write_text(payload)
        begin = time.perf_counter(); failure = None; code = None
        with prefix.with_suffix('.responses.jsonl').open('w') as out, prefix.with_suffix('.stderr.log').open('w') as err:
            try:
                proc = subprocess.run(command,input=payload,text=True,stdout=out,stderr=err,timeout=remain)
                code = proc.returncode
            except subprocess.TimeoutExpired:
                failure = 'process_timeout'
        rows = [json.loads(s) for s in prefix.with_suffix('.responses.jsonl').read_text().splitlines() if s.strip()]
        if len(rows)>len(pending): raise ValueError('native returned extra responses')
        for req,res in zip(pending,rows):
            record = {'request':req,'response':res,'status':'ok','error':None,'attempt':len(attempts)}
            try: record['audit'] = audit_response(req,res,True)
            except ValueError as exc: record.update(status='audit_failed',error=str(exc))
            records.append(record)
        attempts.append({'prefix':prefix.relative_to(root).as_posix(),'seconds':time.perf_counter()-begin,
                         'exit_code':code,'error':failure,'requested':len(pending),'returned':len(rows),
                         'sha256':{suffix:sha256_file(prefix.with_suffix(suffix)) for suffix in
                                   ('.requests.jsonl','.responses.jsonl','.stderr.log')}})
        pending = pending[len(rows):]
        if not pending: break
        stderr = prefix.with_suffix('.stderr.log').read_text()
        if failure or 'MODEL_READY ' not in stderr: break
        if code==0: raise ValueError('successful native process omitted requests')
        req = pending.pop(0)
        records.append({'request':req,'response':None,'status':'native_failed',
                        'error':stderr.splitlines()[-1] if stderr.splitlines() else 'no error detail','attempt':len(attempts)-1})
    records += [{'request':r,'response':None,'status':'not_run','error':'process/time limit or model initialization failure','attempt':None} for r in pending]
    result = {'schema':'jungle-standard-teacher-batch-v1','records':records,'attempts':attempts,
              'elapsed_seconds':time.perf_counter()-start,'status_counts':dict(Counter(r['status'] for r in records)),
              'assets':manifest}
    write_json(folder/'result.json',result); return result


def generate(root,protocol):
    cfg = committed_config(root,protocol); output = root/cfg['output']; output.mkdir(parents=True)
    if (output/'package.json').exists(): raise ValueError('preserve previous package')
    start = time.perf_counter(); package = generate_package(cfg)
    write_json(output/'package.json',package)
    result = {**provenance(root,protocol),'elapsed_seconds':time.perf_counter()-start,
              'package_path':(output/'package.json').relative_to(root).as_posix(),
              'package_sha256':sha256_file(output/'package.json'),'coverage':package['coverage']}
    write_json(output/'generation.json',result); return result


def checked_package(root,cfg):
    output = root/cfg['output']; generation = json.loads((output/'generation.json').read_text())
    if sha256_file(output/'package.json')!=generation['package_sha256']: raise ValueError('package changed')
    for p,h in generation['code_sha256'].items():
        if sha256_file(root/p)!=h: raise ValueError('generation implementation changed')
    return output,json.loads((output/'package.json').read_text())


def pilot(root,protocol):
    cfg = committed_config(root,protocol); output,package = checked_package(root,cfg)
    requests = [request(c,v) for c in probe_cases(package) for v in (32,64)]
    result = run_native(root,cfg,output/'pilot',requests,cfg['limits']['pilot_seconds'])
    costs = [r['response']['neural_seconds']+sum(s['seconds'] for s in r['response']['search_stages'])
             for r in result['records'] if r['status']=='ok' and r['request']['visits']==64 and r['response']['winner'] is None]
    known = {r['request']['id'] for r in result['records'] if r['status']=='ok' and r['request']['visits']==64}
    remaining = sum(request(c,64)['id'] not in known for c in unique_cases(package))
    overhead = max(0.,result['elapsed_seconds']-sum(
        r['response'].get('neural_seconds',0)+sum(s['seconds'] for s in r['response'].get('search_stages',[]))
        for r in result['records'] if r['response'] is not None))
    forecast = 2*max(costs)*remaining+cfg['limits']['max_processes']*overhead if costs else None
    decision = {**provenance(root,protocol),'package_sha256':sha256_file(output/'package.json'),
                'pilot_result_sha256':sha256_file(output/'pilot/result.json'),'remaining_requests':remaining,
                'max_64_search_plus_nn_seconds':max(costs) if costs else None,'overhead_seconds':overhead,
                'forecast_seconds':forecast,'main_seconds':cfg['limits']['main_seconds'],
                'proceed':all(r['status']=='ok' for r in result['records']) and forecast is not None and forecast<=cfg['limits']['main_seconds']}
    write_json(output/'cost-decision.json',decision); return decision


def main_batch(root,protocol):
    cfg = committed_config(root,protocol); output,package = checked_package(root,cfg)
    decision = json.loads((output/'cost-decision.json').read_text())
    if (decision['protocol_sha256']!=sha256_file(protocol) or decision['package_sha256']!=sha256_file(output/'package.json') or
            decision['pilot_result_sha256']!=sha256_file(output/'pilot/result.json') or not decision['proceed']):
        raise ValueError('main batch requires unchanged successful cost decision')
    previous = json.loads((output/'pilot/result.json').read_text())
    known = {r['request']['id'] for r in previous['records'] if r['status']=='ok' and r['request']['visits']==64}
    requests = [request(c,64) for c in unique_cases(package) if request(c,64)['id'] not in known]
    result = run_native(root,cfg,output/'main',requests,cfg['limits']['main_seconds'])
    write_json(output/'execution.json',{**provenance(root,protocol),'main_result_sha256':sha256_file(output/'main/result.json'),
                                      'pilot_result_sha256':sha256_file(output/'pilot/result.json'),
                                      'cost_decision_sha256':sha256_file(output/'cost-decision.json')})
    if sum(p.stat().st_size for p in output.rglob('*') if p.is_file())>cfg['limits']['artifact_bytes']:
        raise ValueError('pilot artifact budget exceeded')
    return {k:result[k] for k in ('elapsed_seconds','status_counts')}


def label(record):
    r = record['response']; side = r['state']['side']
    if r['winner'] is not None:
        return [float(r['winner']==side),float(r['winner']==-side),float(r['winner']==0)]
    w = r['search_stages'][0]['values']['white_wld']
    return w if side==-1 else [w[1],w[0],w[2]]


def summarize_labels(package,records):
    labels = {r['request']['id']:label(r) for r in records if r['status']=='ok'}
    rows = []; buckets = defaultdict(list)
    for c in unique_cases(package):
        p = labels.get(c['id']+'@64')
        if p is None: continue
        item = {'id':c['id'],'policy':c['policy'],'kind':c['kind'],'ply':c['position']['ply'],'side_wld':p,
                'terminal':c['history']['result'] is not None}
        rows.append(item); buckets[c['policy']].append(item)
    summaries = {}
    for name,group in [('all',rows),*buckets.items()]:
        if not group:
            summaries[name] = {'states':0}
            continue
        summaries[name] = {'states':len(group),'terminal_states':sum(r['terminal'] for r in group),
                           'argmax_wld_counts':dict(Counter(('win','loss','draw')[max(range(3),key=lambda i:r['side_wld'][i])] for r in group)),
                           'draw_ge_0_95':sum(r['side_wld'][2]>=.95 for r in group),
                           'mean_side_wld':[statistics.mean(r['side_wld'][i] for r in group) for i in range(3)],
                           'winloss_range':[min(r['side_wld'][0]-r['side_wld'][1] for r in group),max(r['side_wld'][0]-r['side_wld'][1] for r in group)]}
    stability = []
    for c in probe_cases(package):
        a,b = labels.get(c['id']+'@32'),labels.get(c['id']+'@64')
        if a is None or b is None: continue
        stability.append({'id':c['id'],'wld32':a,'wld64':b,'total_variation':sum(abs(x-y) for x,y in zip(a,b))/2,
                          'utility_abs_change':abs((a[0]-a[1])-(b[0]-b[1])),
                          'argmax_changed':max(range(3),key=lambda i:a[i])!=max(range(3),key=lambda i:b[i])})
    contrasts = []
    for c in package['candidates']:
        if c['kind']!='anchor': continue
        siblings = [s for s in package['candidates'] if s['parent_id']==c['id']]
        if len(siblings)<2: continue
        a,b = [labels.get(s['id']+'@64') for s in siblings]
        if a is None or b is None: continue
        # Child is opponent-to-move: negate utility to compare the mover's options.
        u,v = a[1]-a[0],b[1]-b[0]
        contrasts.append({'parent_id':c['id'],'children':[s['id'] for s in siblings],
                          'mover_utilities':[u,v],'abs_gap':abs(u-v),
                          'same_inventory':sorted(x for x in siblings[0]['position']['board'] if x)==
                                           sorted(x for x in siblings[1]['position']['board'] if x)})
    return {'labels64':rows,'distribution':summaries,'stability32_64':stability,
            'stability_summary':{'pairs':len(stability),'max_total_variation':max((s['total_variation'] for s in stability),default=0),
                                 'median_total_variation':statistics.median(s['total_variation'] for s in stability) if stability else None,
                                 'argmax_changes':sum(s['argmax_changed'] for s in stability)},
            'branch_contrasts':contrasts,'contrast_summary':{'pairs':len(contrasts),
                'same_inventory_pairs':sum(c['same_inventory'] for c in contrasts),
                'gap_ge_0_1':sum(c['abs_gap']>=.1 for c in contrasts),
                'same_inventory_gap_ge_0_1':sum(c['same_inventory'] and c['abs_gap']>=.1 for c in contrasts)},
            'scope':'fixed engine/budget estimates; not outcomes or independent samples; no CE or strength claim'}


def analyze(root,protocol):
    cfg = committed_config(root,protocol); output,package = checked_package(root,cfg)
    names = [name for name in ('pilot','main') if (output/name/'result.json').exists()]
    batches = [json.loads((output/name/'result.json').read_text()) for name in names]
    records = [r for b in batches for r in b['records']]
    result = {**provenance(root,protocol),'package_sha256':sha256_file(output/'package.json'),
              'batch_sha256':{name:sha256_file(output/name/'result.json') for name in names},
              'coverage':package['coverage'],**summarize_labels(package,records),
              'status_counts':dict(Counter(r['status'] for r in records)),
              'generation_seconds':json.loads((output/'generation.json').read_text())['elapsed_seconds'],
              'batch_seconds':{name:b['elapsed_seconds'] for name,b in zip(names,batches)},
              'nn_rows':sum(r['response'].get('nn_rows',0) for r in records if r['response'] is not None),
              'search_seconds':sum(s['seconds'] for r in records if r['response'] is not None for s in r['response'].get('search_stages',[])),
              'new_training':False,'old_D_E_opened':False,
              'artifact_bytes_before_analysis':sum(p.stat().st_size for p in output.rglob('*') if p.is_file())}
    if (output/'analysis.json').exists(): raise ValueError('preserve previous analysis')
    write_json(output/'analysis.json',result); return result
