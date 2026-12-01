"""Nested fixed-teacher standard datasets; no confirmation labels in preparation."""
from collections import Counter, defaultdict
import json
import random
import time

from . import standard_dataset as standard
from .development import sha256_file
from .standard_training_inputs import load
from .standard_readiness_verification import check_random_recipe
from .supervision_study import committed_config, provenance
from .teacher_session import TeacherSession
from ..engine.context import observation
from ..engine.game import Game
from ..engine.rules import Move, Position, adjudicate, initial_position, legal_moves
from ..engine.search import MATE, search
from ..engine.teacher import write_json
from ..engine.teacher_v2 import audit


def check_inputs(root,cfg):
    standard.inputs(root,cfg)
    quality=json.loads((root/cfg['inputs']['quality']['path']).read_text())
    if not quality['passed']:
        raise ValueError('original teacher quality gate failed')


def protected(root,cfg):
    result=standard.protected_families(root,cfg)
    for key in cfg['protected_packages']:
        package=json.loads((root/cfg['inputs'][key]['path']).read_text())
        for episode in package['games']:
            result.update(standard.family(p) for p in Game.replay(episode['log']).positions)
        result.update(standard.family(Position.from_dict(c['position'])) for c in package['candidates'])
    quality=json.loads((root/cfg['inputs']['quality']['path']).read_text())
    for game in quality['games']:
        record=json.loads((root/game['path']).read_text())
        result.update(standard.family(p) for p in Game.replay(record['log']).positions)
    return result


def generate(root,protocol):
    cfg=committed_config(root,protocol);check_inputs(root,cfg)
    output=root/cfg['output'];output.mkdir(parents=True,exist_ok=False)
    tick=time.perf_counter();deadline=tick+cfg['limits']['generation_seconds']
    frozen=standard.FrozenEvaluator.load(root/cfg['inputs']['frozen_f1']['path'],cfg['inputs']['frozen_f1']['sha256'])
    recipe=cfg['generation'];games=[]
    counts=recipe['games_per_profile']; total=sum(counts.values())
    for pi,profile in enumerate(recipe['profiles']):
        for i in range(total):
            role='train' if i<counts['train'] else 'dev' if i<counts['train']+counts['dev'] else 'confirmation'
            seed=recipe['seed']+pi*10000+i;rng=random.Random(seed);game=Game(initial_position());turns=[]
            identifier=f'fs1-p{pi}-g{i}'
            while adjudicate(game.position) is None:
                if time.perf_counter()>=deadline:raise TimeoutError('scale generation deadline')
                p=game.position;policy=profile[0 if p.side==1 else 1];s=None
                if p.ply<16 or policy=='random' or rng.random()<recipe['epsilon']:
                    move=rng.choice(legal_moves(p));action='random'
                else:
                    s=search(p,standard.handcrafted if policy=='hand' else frozen,max_depth=2,max_nodes=100000)
                    if s.completed_depth!=2 and not(s.stop_reason=='proven_win' and s.value>=MATE-2):
                        raise ValueError('incomplete generation search')
                    move=s.move;action=policy+'-depth2'
                turns.append({'policy':policy,'action':action,'search':None if s is None else s.to_dict()});game.push(move)
            games.append({'id':identifier,'seed':seed,'profile':profile,'role':role,'log':game.to_dict(),
                'turns':turns,'anchor_slots':standard.anchor_slots(game,6)})
            write_json(output/'generation-progress.json',{'completed_games':len(games),'last_id':identifier})
            print('generation',identifier,role,'plies',len(game.moves),flush=True)
    candidates,decisions=standard.natural_candidates(games,cfg)
    plan=standard.split_plan(games,candidates,protected(root,cfg),16)
    package={'schema':'jungle-standard-dataset-candidates-v1','games':games,'candidates':candidates,
        'decisions':decisions,'split_plan':plan}
    write_json(output/'package.json',package)
    turns=standard.verify_generation(package)
    for ep in games:
        pi,index=[int(v[1:]) for v in ep['id'].split('-')[-2:]]
        if ep['seed']!=recipe['seed']+pi*10000+index or ep['profile']!=recipe['profiles'][pi]:
            raise ValueError('scale seed/profile differs')
        check_random_recipe(ep,recipe)
    result={**provenance(root,protocol),'package_sha256':sha256_file(output/'package.json'),
        'games':len(games),'roles':plan['roles'],'quarantined':plan['quarantined'],
        'independently_replayed_moves':turns,'elapsed_seconds':time.perf_counter()-tick,'confirmation_scored':False}
    write_json(output/'generation.json',result);return result


def compact(response):
    return {k:response[k] for k in ('id','state','winner','action','chosen_move')} | {
        'search_stages':[{'values':stage['values']} for stage in response['search_stages']]}


def labels(root,protocol):
    cfg=committed_config(root,protocol);check_inputs(root,cfg);output=root/cfg['output']
    generated=cfg['inputs']['generated_package']
    if sha256_file(output/'package.json')!=generated['sha256']:raise ValueError('generated package differs')
    if (output/'labels.json').exists():raise ValueError('preserve scale labeling')
    package=json.loads((output/'package.json').read_text());episodes={e['id']:e for e in package['games']}
    if any(package['split_plan']['roles'][s]['components']<cfg['min_components'][s] for s in ('train','dev','confirmation')):
        raise ValueError('scale split support insufficient')
    teacher=standard.native_config(root,cfg);tick=time.perf_counter();deadline=tick+cfg['limits']['label_seconds']
    responses={};counts=Counter();anchors=standard.retained(package,'anchor')
    def storage_check():
        if sum(p.stat().st_size for p in output.rglob('*') if p.is_file())>cfg['limits']['artifact_bytes']:
            raise ValueError('label storage budget exceeded')
    with TeacherSession(root,teacher,output/'label-transport',deadline) as native:
        for c in anchors:
            response=native.ask(standard.request(c,episodes[c['episode_id']],'recommend'))
            responses[c['id']]=compact(response);counts['anchor_responses']+=1
            if counts['anchor_responses']%64==0:
                storage_check();print('label anchors',counts['anchor_responses'],'/',len(anchors),flush=True)
        added=[]
        for c in anchors:
            move=responses[c['id']]['chosen_move']
            if move is None or move in [x['move'] for x in package['candidates'] if x['parent_id']==c['id']]:continue
            game=Game(Position.from_dict(c['position']));game.push(Move(*move))
            new={**c,'id':c['id']+'-teacher','kind':'teacher-recommendation','parent_id':c['id'],
                'move':move,'position':game.position.to_dict()};added.append(new)
            next(d for d in package['decisions'] if d['parent_id']==c['id'])['children'].append(new['id'])
        package['candidates']+=added
        package['split_plan']=standard.split_plan(package['games'],package['candidates'],protected(root,cfg),16)
        write_json(output/'expanded-package.json',package)
        if any(package['split_plan']['roles'][s]['components']<cfg['min_components'][s] for s in ('train','dev','confirmation')):
            raise ValueError('recommended branches reduced independent support below protocol gate')
        children=[c for c in standard.retained(package) if c['kind']!='anchor']
        for c in children:
            response=native.ask(standard.request(c,episodes[c['episode_id']],'root'))
            responses[c['id']]=compact(response);counts['child_responses']+=1
            if counts['child_responses']%64==0:
                storage_check();print('label children',counts['child_responses'],'/',len(children),flush=True)
        write_json(output/'compact-responses.json',responses)
    result={**provenance(root,protocol),'counts':dict(counts),'added_recommendations':len(added),
        'roles':package['split_plan']['roles'],'seconds':time.perf_counter()-tick,'confirmation_scored':False,
        'transport_sha256':{n:sha256_file(output/'label-transport'/n) for n in ('requests.jsonl','responses.jsonl','stderr.log')},
        'expanded_package_sha256':sha256_file(output/'expanded-package.json')}
    write_json(output/'labels.json',result);return result


def levels_for(rows,old_ids,target):
    groups={}
    for r in rows:
        groups.setdefault(r['group_id'],[]).append(r)
    old_groups={r['group_id'] for r in rows if r['episode_id'] in old_ids}
    if any(any(r['episode_id'] not in old_ids for r in groups[g]) for g in old_groups):
        raise ValueError('new game bridged an old A component')
    def key(g):
        identity=min(r['episode_id'] for r in groups[g]);parts=identity.split('-')
        return int(identity.startswith('fs1-')),int(parts[-1][1:]),int(parts[-2][1:]),identity
    rounds=defaultdict(set)
    for g in set(groups)-old_groups:
        rounds[key(g)[:2]].add(g)
    chosen=set(old_groups);total=sum(len(groups[g]) for g in chosen)
    # Include every retained strategy in the same predeclared source/seed round.
    # Missing or connected episodes remain explicit; four components is not a strategy round.
    for round_id,gs in sorted(rounds.items()):
        if total>=target:break
        chosen.update(gs);total+=sum(len(groups[g]) for g in gs)
    return {'A':sorted(old_groups),'B':sorted(chosen),'C':sorted(groups)}


def decisions_from_training_rows(rows):
    children={}
    for r in rows:
        if r['parent_id'] is not None:
            children.setdefault(r['parent_id'],[]).append(r)
    result=[]
    for parent,rs in children.items():
        if len(rs)<2:continue
        utilities=[r['target_wld'][1]-r['target_wld'][0] for r in rs]
        result.append({'parent_id':parent,'episode_id':rs[0]['episode_id'],'children':[r['id'] for r in rs],
            'parent_utilities':utilities,'gap':max(utilities)-min(utilities),'group_id':rs[0]['group_id'],
            'split':'train','all_children_nonterminal':all(adjudicate(Position.from_dict(r['position'])) is None for r in rs),
            'same_inventory':len({tuple(sorted(p for p in r['position']['board'] if p)) for r in rs})==1})
    return result


def retain_anchor_families(rows,anchor_ids):
    """Keep complete anchor/child families chosen from game metadata, including terminals."""
    return [r for r in rows if (r['parent_id'] or r['id']) in anchor_ids]


def prepare(root,protocol):
    cfg=committed_config(root,protocol);check_inputs(root,cfg);output=root/cfg['output'];prepared=output/'prepared'
    prepared.mkdir(exist_ok=False);tick=time.perf_counter()
    package=json.loads((output/'expanded-package.json').read_text())
    responses=json.loads((output/'compact-responses.json').read_text())
    plan=standard.split_plan(package['games'],package['candidates'],protected(root,cfg),16)
    if plan!=package['split_plan']:raise ValueError('split drift')
    new_rows,new_decisions=standard.build_rows(package,responses)
    from .transfer_dataset import same_inventory
    same_inventory(package,new_decisions)
    # A TRAIN-only view paired with this batch's new dev prevents opening historical dev labels.
    dev_path=prepared/'dev.jsonl'
    new_dev=[r for r in new_rows if r['split']=='dev']
    dev_path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in new_dev))
    dev_item={'path':dev_path.relative_to(root).as_posix(),'sha256':sha256_file(dev_path),
        'bytes':dev_path.stat().st_size,'rows':len(new_dev)}
    def old_train(manifest,anchor_ids=None):
        view={'schema':'jungle-standard-teacher-manifest-v1','splits':{'train':manifest['splits']['train'],'dev':dev_item}}
        selected=load(root,view)['train']
        raw=[json.loads(line) for line in (root/manifest['splits']['train']['path']).read_text().splitlines()]
        compatible=len(selected)
        if anchor_ids is not None:
            selected=retain_anchor_families(selected,anchor_ids)
            raw=retain_anchor_families(raw,anchor_ids)
        return selected,decisions_from_training_rows(raw),compatible
    old_manifest=json.loads((root/cfg['inputs']['old_manifest']['path']).read_text())
    old,old_decisions,_=old_train(old_manifest)
    if len(old)!=548:raise ValueError('A must preserve exactly 548 old effective rows')
    old_ids={r['episode_id'] for r in old}
    older_manifest=json.loads((root/cfg['inputs']['older_manifest']['path']).read_text())
    prior=json.loads((root/cfg['inputs']['old_standard']['path']).read_text())
    anchor_ids={e['id']+'-t'+str(slot) for e in prior['games']
        for slot in standard.anchor_slots(Game.replay(e['log']),cfg['reuse']['anchors_per_game'])}
    older,older_decisions,older_compatible=old_train(older_manifest,anchor_ids)
    older_ids={r['episode_id'] for r in older}
    if (older_compatible!=cfg['reuse']['older_compatible_effective_rows']
        or len(older)!=cfg['reuse']['older_included_effective_rows'] or old_ids&older_ids):
        raise ValueError('six-anchor older reusable TRAIN inventory differs')
    decisions=[d for d in old_decisions if d['episode_id'] in old_ids]+[d for d in older_decisions if d['episode_id'] in older_ids]+new_decisions
    rows=old+older+new_rows
    manifest={'schema':'jungle-standard-teacher-manifest-v1','splits':{},
        'package_sha256':sha256_file(output/'expanded-package.json'),'protocol':provenance(root,protocol),
        'split_plan':plan,'old_training_manifest':cfg['inputs']['old_manifest']}
    for split in ('train','dev'):
        selected=[r for r in rows if r['split']==split];path=prepared/(split+'.jsonl')
        path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in selected))
        manifest['splits'][split]={'path':path.relative_to(root).as_posix(),'sha256':sha256_file(path),
            'bytes':path.stat().st_size,'rows':len(selected),'components':len({r['group_id'] for r in selected})}
    write_json(prepared/'decisions.json',decisions)
    confirmation=[c for c in package['candidates'] if plan['assignments'].get(c['episode_id'],{}).get('role')=='confirmation']
    write_json(prepared/'confirmation-structure.json',confirmation)
    manifest['decisions_sha256']=sha256_file(prepared/'decisions.json')
    manifest['confirmation_structure_sha256']=sha256_file(prepared/'confirmation-structure.json')
    write_json(prepared/'manifest.json',manifest)
    effective=load(root,manifest);levels=levels_for(effective['train'],old_ids,2000)
    write_json(prepared/'levels.json',levels)
    summaries={}
    episode_profiles={e['id']:tuple(e['profile']) for e in package['games']}
    for source in cfg['protected_packages']:
        prior=json.loads((root/cfg['inputs'][source]['path']).read_text())
        for e in prior['games']:episode_profiles.setdefault(e['id'],tuple(e['profile']))
    for name,gs in levels.items():
        rs=[r for r in effective['train'] if r['group_id'] in gs]
        support={i for r in rs for i in __import__('jungle_nnue.features',fromlist=['extract_features']).extract_features(r).active_ids}
        episode_ids={r['episode_id'] for r in rs};profile_counts=Counter('/'.join(episode_profiles[e]) for e in episode_ids)
        mass=sum(r['weight'] for r in rs);profile_mass=defaultdict(float)
        for r in rs:profile_mass['/'.join(episode_profiles[r['episode_id']])]+=r['weight']/mass
        if set(profile_counts)!={'random/random','hand/hand','f1/hand','hand/f1'} or any(not .15<=w<=.35 for w in profile_mass.values()):
            raise ValueError('actual strategy mass deviates from predeclared balance tolerance')
        summaries[name]={'rows':len(rs),'components':len(gs),'episodes':len({r['episode_id'] for r in rs}),
            'profile_episodes':dict(profile_counts),'profile_weight_mass':dict(profile_mass),
            'piece_bins':dict(Counter('1-8' if sum(p!=0 for p in r['board'])<=8 else '9-12' if sum(p!=0 for p in r['board'])<=12 else '13-16' for r in rs)),
            'position_ids':len(support),'unseen_dev_rows':sum(any(i not in support for i in __import__('jungle_nnue.features',fromlist=['extract_features']).extract_features(r).active_ids) for r in effective['dev'])}
    if not(set(levels['A'])<=set(levels['B'])<=set(levels['C'])):raise ValueError('non-nested scales')
    if summaries['A']['rows']!=548 or summaries['B']['rows']<1800 or summaries['C']['rows']<5000:
        raise ValueError('effective scale targets not reached; preserve material and adjust by metadata only')
    if any(plan['roles'][s]['components']<cfg['min_components'][s] for s in ('train','dev','confirmation')) or len({r['group_id'] for r in effective['dev']})<cfg['min_components']['dev']:
        raise ValueError('final effective independent split support gate failed')
    # Re-audit saved native output and lineage one response at a time; no repeated teacher calls.
    native_count=0;req_path=output/'label-transport/requests.jsonl';res_path=output/'label-transport/responses.jsonl'
    labels_report=json.loads((output/'labels.json').read_text())
    for name,h in labels_report['transport_sha256'].items():
        if sha256_file(output/'label-transport'/name)!=h:raise ValueError('saved transport changed')
    with req_path.open() as reqs,res_path.open() as vals:
        import itertools
        for req_line,res_line in itertools.zip_longest(reqs,vals):
            if req_line is None or res_line is None:raise ValueError('saved transport length differs')
            req=json.loads(req_line);res=json.loads(res_line)
            audit(req,res,independent=True)
            if req['id'] not in responses or compact(res)!=responses[req['id']]:raise ValueError('compact label differs')
            ep=next(e for e in package['games'] if req['id'].startswith(e['id']+'-t'))
            c=next(c for c in package['candidates'] if c['id']==req['id'])
            if req!=standard.request(c,ep,req['mode']):raise ValueError('teacher history lineage differs')
            if ep['role']=='confirmation':raise ValueError('confirmation scored during training preparation')
            native_count+=1
    result={**provenance(root,protocol),'schema':'jungle-scale-dataset-verification-v1','ready_for_training':True,
        'scales':summaries,'dev_rows':len(effective['dev']),'dev_components':len({r['group_id'] for r in effective['dev']}),
        'confirmation_structural_rows':len(confirmation),'confirmation_components':plan['roles']['confirmation']['components'],
        'native_responses_independently_audited':native_count,'reused_standard_labels':len(old)+len(older),
        'older_compatible_labels_available':older_compatible,'older_labels_included':len(older),
        'older_labels_excluded_for_sampling_consistency':older_compatible-len(older),
        'reused_anchors_per_game':cfg['reuse']['anchors_per_game'],
        'old_source_labels_reused':0,'confirmation_scored':False,'manifest_sha256':sha256_file(prepared/'manifest.json'),
        'levels_sha256':sha256_file(prepared/'levels.json'),'elapsed_seconds':time.perf_counter()-tick}
    write_json(output/'audit.json',result);return result
