"""Complete-game teacher dataset preparation with protected splits; no optimization."""
from collections import Counter
import gzip
import json
import random
import time
from pathlib import Path
from .development import sha256_file
from .grouping import GameGroups
from .katago_v201 import board_family
from .supervision_study import committed_config
from ..engine.context import observation
from ..engine.evaluation import FrozenEvaluator, handcrafted
from ..engine.game import Game, position_hash
from ..engine.rules import Move, Position, adjudicate, initial_position, legal_moves
from ..engine.search import MATE, search
from ..engine.teacher import write_json
from ..engine.teacher_v2 import batch, label
from ..engine.verification import digest, independent_play, independent_outcome


def family(p):
    return board_family(observation(p,check_terminal=False)['board'],0,'draw','none')


def inputs(root,cfg):
    for item in cfg['inputs'].values():
        if sha256_file(root/item['path'])!=item['sha256']: raise ValueError('preparation input changed: '+item['path'])


def provenance(root,protocol):
    import subprocess
    paths=[Path(__file__),Path(__file__).with_name('standard_dataset_audit.py')]
    paths+=sorted((root/'src/jungle_nnue/engine').glob('*.py'))
    return {'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
            'protocol_sha256':sha256_file(protocol),
            'code_sha256':{p.relative_to(root).as_posix():sha256_file(p) for p in paths}}


def anchor_slots(game,limit=10):
    """Metadata only: endpoints, first sparse/captures, then length quantiles."""
    end=len(game.moves); valid=range(17,end+1); priorities=[end,end-1]
    for pieces in (8,12):
        priorities += [next((i for i in valid if sum(v!=0 for v in game.positions[i].board)<=pieces),end)]
    captures=[i for i in valid if game.positions[i].no_capture==0]
    if captures: priorities += [captures[0],captures[-1]]
    priorities += [17]+[max(17,round(17+(end-17)*q)) for q in (.15,.35,.55,.75,.9)]+[32,64,96,128,192,256]
    selected=[]
    for slot in priorities:
        if slot in valid and slot not in selected: selected.append(slot)
        if len(selected)==limit: break
    return sorted(selected)


def generate_games(cfg,frozen):
    recipe=cfg['generation']; deadline=time.perf_counter()+cfg['limits']['generation_seconds']; games=[]
    for pi,profile in enumerate(recipe['profiles']):
        for index in range(6):
            identifier=f'p{pi}-g{index}'; seed=recipe['seed']+pi*100+index
            rng=random.Random(seed); game=Game(initial_position()); turns=[]
            role='train' if index<4 else 'dev' if index==4 else 'confirmation'
            while adjudicate(game.position) is None:
                if time.perf_counter()>=deadline: raise ValueError('complete-game generation time budget exceeded')
                p=game.position; policy=profile[0 if p.side==1 else 1]; result=None
                if p.ply<recipe['public_prefix_plies'] or policy=='random' or rng.random()<recipe['epsilon']:
                    move=rng.choice(legal_moves(p)); action='random'
                else:
                    if policy not in ('hand','f1'): raise ValueError('unsupported policy')
                    result=search(p,handcrafted if policy=='hand' else frozen,max_depth=2,max_nodes=recipe['search_nodes'])
                    if result.completed_depth!=2 and not (result.stop_reason=='proven_win' and result.value>=MATE-2):
                        raise ValueError('generation interrupted before full two-layer search')
                    move=result.move; action=policy+'-depth2'
                turns.append({'policy':policy,'action':action,'search':None if result is None else result.to_dict()})
                game.push(move)
            games.append({'id':identifier,'seed':seed,'profile':profile,'role':role,'log':game.to_dict(),
                          'turns':turns,'anchor_slots':anchor_slots(game,recipe['anchors_per_game'])})
            print(identifier,role,len(game.moves),game.to_dict()['result'],flush=True)
    return games


def protected_families(root,cfg):
    with gzip.open(root/cfg['inputs']['historical_graph']['path'],'rt') as stream: graph=json.load(stream)
    protected={b for _,b in graph['edges']}
    old=json.loads((root/cfg['inputs']['pilot_package']['path']).read_text())
    for c in old['candidates']: protected.update(family(p) for p in Game.replay(c['history']).positions)
    return protected


def split_plan(games,branches,protected,prefix=16):
    graph=GameGroups(); episode_families={}; historical_hits={}
    for episode in games:
        game=Game.replay(episode['log']); families={family(p) for p in game.positions[prefix+1:]}
        families.update(family(Position.from_dict(c['position'])) for c in branches if c['episode_id']==episode['id'])
        episode_families[episode['id']]=families; historical_hits[episode['id']]=len(families&protected)
        for f in sorted(families): graph.add(episode['id'],f)
    priorities={'train':0,'dev':1,'confirmation':2}; by_id={e['id']:e for e in games}; assignments={}; quarantined={}
    for group,members in graph.components().items():
        best=max(priorities[by_id[m]['role']] for m in members)
        for member in members:
            reason='historical_family' if historical_hits[member] else 'cross_role_component' if priorities[by_id[member]['role']]<best else None
            if reason: quarantined[member]=reason
            else: assignments[member]={'group_id':group,'role':by_id[member]['role']}
    roles={r:set() for r in priorities}
    for e,a in assignments.items(): roles[a['role']].update(episode_families[e])
    overlaps={a+'__'+b:len(roles[a]&roles[b]) for a in roles for b in roles if a<b}
    if any(overlaps.values()) or any(roles[r]&protected for r in roles): raise ValueError('split protection failed')
    return {'assignments':assignments,'quarantined':quarantined,'historical_hits':historical_hits,
            'post_prefix_components':graph.report(),'overlap_families':overlaps,
            'roles':{role:{'episodes':sum(a['role']==role for a in assignments.values()),
                           'components':len({a['group_id'] for a in assignments.values() if a['role']==role}),
                           'families':len(roles[role])} for role in priorities},
            'public_prefix_exception':f'common standard root and first {prefix} complete turns; no rows before turn {prefix+1}'}


def natural_candidates(games,cfg):
    candidates=[]; decisions=[]
    for episode in games:
        game=Game.replay(episode['log'])
        for slot in episode['anchor_slots']:
            p=game.positions[slot]; anchor=f"{episode['id']}-t{slot}"
            candidates.append({'id':anchor,'episode_id':episode['id'],'slot':slot,'kind':'anchor',
                               'parent_id':None,'move':None,'position':p.to_dict()})
            if adjudicate(p): continue
            actual=game.moves[slot]; moves=[actual]; rng=random.Random(episode['seed']*1000+slot)
            alternatives=[m for m in legal_moves(p) if m!=actual]
            count=2 if episode['role']=='confirmation' else 1
            moves+=rng.sample(alternatives,min(count,len(alternatives))); ids=[]
            for j,m in enumerate(moves):
                child=Game(p); child.push(m); identifier=anchor+f'-b{j}'
                candidates.append({'id':identifier,'episode_id':episode['id'],'slot':slot,
                                   'kind':'natural' if j==0 else 'uniform-alternative','parent_id':anchor,
                                   'move':m.to_list(),'position':child.position.to_dict()}); ids.append(identifier)
            decisions.append({'parent_id':anchor,'episode_id':episode['id'],'children':ids})
    return candidates,decisions


def verify_generation(package):
    count=0
    for episode in package['games']:
        state=initial_position().to_dict(); game=Game.replay(episode['log'])
        if episode['log']['initial']!=state: raise ValueError('nonstandard initial state')
        for record in episode['log']['moves']:
            state=independent_play(state,record['move']); count+=1
            if digest(state)!=record['position_sha256']: raise ValueError('independent trajectory hash differs')
        if state!=episode['log']['final'] or independent_outcome(state)!=episode['log']['result']:
            raise ValueError('independent complete outcome differs')
        for c in (c for c in package['candidates'] if c['episode_id']==episode['id']):
            anchor=game.positions[c['slot']].to_dict()
            state=anchor if c['kind']=='anchor' else independent_play(anchor,c['move'])
            if c['position']!=state: raise ValueError('independent branch differs')
    return count


def generate(root,protocol):
    cfg=committed_config(root,protocol); inputs(root,cfg); output=root/cfg['output']; output.mkdir(parents=True)
    frozen=FrozenEvaluator.load(root/cfg['inputs']['frozen_f1']['path'],cfg['inputs']['frozen_f1']['sha256'])
    tick=time.perf_counter(); games=generate_games(cfg,frozen); candidates,decisions=natural_candidates(games,cfg)
    plan=split_plan(games,candidates,protected_families(root,cfg),cfg['generation']['public_prefix_plies'])
    package={'schema':'jungle-standard-dataset-candidates-v1','games':games,'candidates':candidates,'decisions':decisions,'split_plan':plan}
    write_json(output/'package.json',package); turns=verify_generation(package)
    report={**provenance(root,protocol),'package_sha256':sha256_file(output/'package.json'),
            'elapsed_seconds':time.perf_counter()-tick,'games':len(games),'independent_turns':turns,
            'terminals':dict(Counter(e['log']['result']['reason'] for e in games)),
            'candidate_piece_counts':dict(Counter(str(sum(v!=0 for v in c['position']['board'])) for c in candidates)),
            'roles':plan['roles'],'quarantined':plan['quarantined'],'training_started':False}
    write_json(output/'generation.json',report); return report


def request(c,episode,mode,visits=64):
    moves=[m['move'] for m in episode['log']['moves'][:c['slot']]]
    if c['kind']!='anchor': moves.append(c['move'])
    return {'id':c['id'],'initial':episode['log']['initial'],'moves':moves,'visits':visits,'mode':mode}


def retained(package,kind=None):
    selected=package['split_plan']['assignments']
    return [c for c in package['candidates'] if c['episode_id'] in selected and selected[c['episode_id']]['role']!='confirmation'
            and (kind is None or c['kind']==kind)]


def native_config(root,cfg):
    native=json.loads((root/cfg['inputs']['teacher_protocol']['path']).read_text())
    return {**native,'inputs':{}}


def run_labels(root,protocol):
    cfg=committed_config(root,protocol); inputs(root,cfg); output=root/cfg['output']
    package=json.loads((output/'package.json').read_text()); episodes={e['id']:e for e in package['games']}; teacher=native_config(root,cfg)
    if any(package['split_plan']['roles'][r]['components']<cfg['gates']['min_components'][r] for r in ('train','dev','confirmation')):
        raise ValueError('structural gate failed before teacher calls')
    candidates=retained(package,'anchor'); requests=[request(c,episodes[c['episode_id']],'recommend') for c in candidates]
    pilot=json.loads((root/cfg['inputs']['cost_pilot']['path']).read_text())
    anchors=sum(adjudicate(Position.from_dict(c['position'])) is None for c in candidates)
    children=sum(adjudicate(Position.from_dict(c['position'])) is None for c in retained(package) if c['kind']!='anchor')
    # One extra recommendation per nonterminal anchor is the worst allowed expansion.
    overhead=3*max(1.,pilot['elapsed_seconds']-sum(c['root_seconds']+c['recommend_seconds'] for c in pilot['comparisons']))
    forecast={'anchor_seconds':2*pilot['recommend_max_seconds']*anchors+overhead,
              'child_seconds':2*pilot['root_max_seconds']*(children+anchors)+overhead,
              'max_extra_recommendations':anchors,'selection':'metadata-only complete package; no label-based pruning'}
    write_json(output/'cost-gate.json',forecast)
    if forecast['anchor_seconds']>cfg['limits']['anchor_seconds'] or forecast['child_seconds']>cfg['limits']['child_seconds']:
        raise ValueError('teacher cost gate failed; freeze a smaller metadata-only package before labeling')
    result,rows=batch(root,teacher,cfg['teacher_batch_name']+'-anchors',requests,cfg['limits']['anchor_seconds'])
    write_json(output/'anchors-binding.json',{'batch_path':teacher['output']+'/'+cfg['teacher_batch_name']+'-anchors',
                                             'package_sha256':sha256_file(output/'package.json'),**provenance(root,protocol)})
    if not result['complete']: raise ValueError('anchor batch incomplete; preserve transport')
    by_id={r['id']:r for r in rows}; added=[]
    for c in candidates:
        res=by_id[c['id']]
        if res['chosen_move'] is None: continue
        existing=[x for x in package['candidates'] if x['parent_id']==c['id']]
        if res['chosen_move'] in [x['move'] for x in existing]: continue
        g=Game(Position.from_dict(c['position'])); g.push(Move(*res['chosen_move']))
        new={**c,'id':c['id']+'-teacher','kind':'teacher-recommendation','parent_id':c['id'],
             'move':res['chosen_move'],'position':g.position.to_dict()}; added.append(new)
        next(d for d in package['decisions'] if d['parent_id']==c['id'])['children'].append(new['id'])
    package['candidates']+=added
    package['split_plan']=split_plan(package['games'],package['candidates'],protected_families(root,cfg),cfg['generation']['public_prefix_plies'])
    write_json(output/'expanded-package.json',package)
    children=[c for c in retained(package) if c['kind']!='anchor']; requests=[request(c,episodes[c['episode_id']],'root') for c in children]
    result,rows=batch(root,teacher,cfg['teacher_batch_name']+'-children',requests,cfg['limits']['child_seconds'])
    write_json(output/'children-binding.json',{'batch_path':teacher['output']+'/'+cfg['teacher_batch_name']+'-children',
                                              'package_sha256':sha256_file(output/'expanded-package.json'),**provenance(root,protocol)})
    if not result['complete']: raise ValueError('child batch incomplete; preserve transport')
    return {'anchor_requests':len(candidates),'child_requests':len(children),'added_recommendations':len(added),
            'roles':package['split_plan']['roles'],'child_seconds':result['elapsed_seconds']}


def read_batch(root,binding):
    folder=root/binding['batch_path']; result=json.loads((folder/'result.json').read_text())
    if not result['complete']: raise ValueError('incomplete native batch')
    for name,expected in result['transport_sha256'].items():
        if sha256_file(folder/name)!=expected: raise ValueError('transport hash changed')
    requests=[json.loads(line) for line in (folder/'requests.jsonl').read_text().splitlines()]
    rows=[json.loads(line) for line in (folder/'responses.jsonl').read_text().splitlines()]
    return requests,rows,result


def build_rows(package,responses):
    assignments=package['split_plan']['assignments']; rows=[]; episodes={e['id']:e for e in package['games']}
    sizes=Counter((c['episode_id'],'anchor' if c['kind']=='anchor' else 'branch') for c in retained(package))
    group_episodes=Counter(a['group_id'] for a in assignments.values())
    for c in retained(package):
        if c['id'] not in responses: raise ValueError('missing retained teacher label')
        p=Position.from_dict(c['position']); res=responses[c['id']]; w=label(res)
        mass=.5/sizes[(c['episode_id'],'anchor' if c['kind']=='anchor' else 'branch')]/group_episodes[assignments[c['episode_id']]['group_id']]
        rows.append({**observation(p,check_terminal=False),'dataset_schema':'jungle-standard-teacher-row-v1','id':c['id'],
                     'position':p.to_dict(),'position_sha256':position_hash(p),'board_family':family(p),
                     'group_id':assignments[c['episode_id']]['group_id'],'episode_id':c['episode_id'],
                     'split':assignments[c['episode_id']]['role'],'sample_kind':c['kind'],'parent_id':c['parent_id'],'move':c['move'],
                     'target_wld':w,'weight':mass,
                     'teacher':{'target':'exact-rule-terminal' if res['winner'] is not None else 'source-root-search-wld',
                                'visits':0 if res['winner'] is not None else 64,'response_id':res['id'],'action':res['action']},
                     'episode_outcome':episodes[c['episode_id']]['log']['result']})
    decisions=[]; row_ids={r['id'] for r in rows}
    for d in package['decisions']:
        ids=[i for i in d['children'] if i in row_ids]
        if len(ids)<2: continue
        utilities=[label(responses[i])[1]-label(responses[i])[0] for i in ids]
        decisions.append({**d,'children':ids,'parent_utilities':utilities,'gap':max(utilities)-min(utilities),
                          'all_children_nonterminal':all(responses[i]['winner'] is None for i in ids),
                          'group_id':assignments[d['episode_id']]['group_id'],'split':assignments[d['episode_id']]['role']})
    return rows,decisions


def prepare(root,protocol):
    cfg=committed_config(root,protocol); inputs(root,cfg); output=root/cfg['output']
    package=json.loads((output/'expanded-package.json').read_text()); responses={}; cost={}
    for name in ('anchors','children'):
        binding=json.loads((output/(name+'-binding.json')).read_text()); requests,rs,result=read_batch(root,binding)
        responses.update({r['id']:r for r in rs}); cost[name]=result['elapsed_seconds']
    rows,decisions=build_rows(package,responses); prepared=output/'prepared'; prepared.mkdir()
    manifest={'schema':'jungle-standard-teacher-manifest-v1','splits':{},'package_sha256':sha256_file(output/'expanded-package.json'),
              'protocol':provenance(root,protocol),'teacher_seconds':cost,'split_plan':package['split_plan']}
    for split in ('train','dev'):
        selected=[r for r in rows if r['split']==split]; path=prepared/(split+'.jsonl')
        path.write_text(''.join(json.dumps(r,separators=(',',':'))+chr(10) for r in selected))
        manifest['splits'][split]={'path':path.relative_to(root).as_posix(),'sha256':sha256_file(path),'bytes':path.stat().st_size,
                                   'rows':len(selected),'components':len({r['group_id'] for r in selected})}
    write_json(prepared/'decisions.json',decisions)
    confirmation=[c for c in package['candidates'] if c['episode_id'] in package['split_plan']['assignments']
                  and package['split_plan']['assignments'][c['episode_id']]['role']=='confirmation']
    write_json(prepared/'confirmation-structure.json',confirmation)
    manifest['decisions_sha256']=sha256_file(prepared/'decisions.json')
    manifest['confirmation_structure_sha256']=sha256_file(prepared/'confirmation-structure.json')
    write_json(prepared/'manifest.json',manifest)
    report={'rows':dict(Counter(r['split'] for r in rows)),'components':package['split_plan']['roles'],
            'teacher_max_category':dict(Counter(('win','loss','draw')[max(range(3),key=lambda i:r['target_wld'][i])] for r in rows)),
            'sample_kinds':dict(Counter(r['sample_kind'] for r in rows)),
            'piece_counts':dict(Counter(str(sum(v!=0 for v in r['position']['board'])) for r in rows)),
            'terminal_rows':sum(r['teacher']['visits']==0 for r in rows),'decision_groups':len(decisions),
            'decision_gaps':{'ge_0.01':sum(d['gap']>=.01 for d in decisions),'ge_0.05':sum(d['gap']>=.05 for d in decisions),
                             'ge_0.1':sum(d['gap']>=.1 for d in decisions)},
            'new_training':False,'confirmation_scored':False,'manifest_sha256':sha256_file(prepared/'manifest.json')}
    write_json(output/'preparation.json',report); return report
