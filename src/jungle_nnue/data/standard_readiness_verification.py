"""Final independent move-set, sampling recipe, asset and resource evidence."""
from collections import Counter, defaultdict
import json
import random
from .development import sha256_file
from .standard_dataset import anchor_slots, native_config, read_batch
from .standard_teacher import assets
from .standard_training_inputs import load
from .supervision_study import committed_config
from ..engine.evaluation import FrozenEvaluator, handcrafted
from ..engine.game import Game
from ..engine.rules import Position
from ..engine.teacher import write_json
from ..engine.verification import exhaustive, independent_moves, independent_play


def check_random_recipe(episode,recipe):
    game=Game.replay(episode['log']); rng=random.Random(episode['seed']); chosen=[]
    if len(episode['turns'])!=len(game.moves): raise ValueError('turn evidence count differs')
    for p,move,turn in zip(game.positions,game.moves,episode['turns']):
        policy=episode['profile'][0 if p.side==1 else 1]
        random_action=p.ply<recipe['public_prefix_plies'] or policy=='random' or rng.random()<recipe['epsilon']
        if turn['policy']!=policy: raise ValueError('side/policy differs')
        if random_action:
            expected=list(rng.choice(independent_moves(p.to_dict())))
            if turn['action']!='random' or turn['search'] is not None or expected!=move.to_list():
                raise ValueError('seeded exploration recipe differs')
        else:
            s=turn['search']
            if turn['action']!=policy+'-depth2' or s['move']!=move.to_list() or not s['pv'] or s['pv'][0]!=move.to_list():
                raise ValueError('search evidence lineage differs')
            if s['completed_depth']!=2 and not (s['stop_reason']=='proven_win' and s['value']>=9998):
                raise ValueError('incomplete search supplied a move')
            if s['nodes']>recipe['search_nodes']: raise ValueError('search node budget differs')
            state=p.to_dict()
            for m in s['pv']: state=independent_play(state,m)
            chosen.append((p,turn,move))
    if episode['anchor_slots']!=anchor_slots(game,recipe['anchors_per_game']):
        raise ValueError('metadata anchor selection differs')
    return chosen


def verify(root,protocol):
    cfg=committed_config(root,protocol); output=root/cfg['output']
    package=json.loads((output/'expanded-package.json').read_text()); checks=[]
    frozen=FrozenEvaluator.load(root/cfg['inputs']['frozen_f1']['path'],cfg['inputs']['frozen_f1']['sha256'])
    for ep in package['games']:
        pi,index=[int(v[1:]) for v in ep['id'].split('-')]
        if ep['seed']!=cfg['generation']['seed']+pi*100+index or ep['profile']!=cfg['generation']['profiles'][pi]:
            raise ValueError('episode seed/profile differs')
        expected_role='train' if index<4 else 'dev' if index==4 else 'confirmation'
        if ep['role']!=expected_role: raise ValueError('preassigned split role differs')
        choices=check_random_recipe(ep,cfg['generation'])
        # First/last per policy on one training episode per profile; no confirmation predictions.
        if index==0 and choices:
            selected=[]
            for policy in sorted({turn['policy'] for _,turn,_ in choices}):
                items=[c for c in choices if c[1]['policy']==policy]
                selected += [items[0],items[-1]] if len(items)>1 else items
            for p,turn,move in selected:
                evaluator=handcrafted if turn['policy']=='hand' else frozen
                value,best=exhaustive(p.to_dict(),2,evaluator)
                if tuple(move.to_list()) not in best or abs(value-turn['search']['value'])>1e-12:
                    raise ValueError('independent exhaustive generation optimum differs')
                checks.append({'episode_id':ep['id'],'ply':p.ply,'policy':turn['policy'],'best_value':value})
    move_states=0; batches={}
    for name in ('anchors','children','stability'):
        binding=json.loads((output/(name+'-binding.json' if name!='stability' else 'stability.json')).read_text())
        reqs,rs,result=read_batch(root,binding); batches[name]=result['elapsed_seconds']
        for res in rs:
            p={'schema':'jungle-position-v1',**{k:res['state'][k] for k in ('board','side','ply','no_capture')},
               'rules':package['games'][0]['log']['initial']['rules']}
            expected=[] if res['winner'] is not None else [list(m) for m in independent_moves(p)]
            if res['moves']!=expected: raise ValueError('independent full move set differs')
            move_states+=1
    native=native_config(root,cfg); assets(root,native)
    build=json.loads((root/native['output']/'build.json').read_text())
    for path,h in build['code_sha256'].items():
        if sha256_file(root/path)!=h: raise ValueError('native build code changed')
    if sha256_file(root/build['binary'])!=build['binary_sha256']: raise ValueError('native binary changed')
    manifest=json.loads((output/'prepared/manifest.json').read_text()); splits=load(root,manifest)
    confirmation=output/'prepared/confirmation-structure.json'
    if sha256_file(confirmation)!=manifest['confirmation_structure_sha256']: raise ValueError('confirmation structure changed')
    items=json.loads(confirmation.read_text())
    allowed={'id','episode_id','slot','kind','parent_id','move','position'}
    if any(set(c)!=allowed for c in items): raise ValueError('teacher/prediction leaked into confirmation structure')
    probe=json.loads((output/'input-check.json').read_text())
    if probe['manifest_sha256']!=sha256_file(output/'prepared/manifest.json') or probe['optimization_steps']!=0:
        raise ValueError('input check binding/optimization differs')
    pilot=json.loads((root/native['output']/'pilot-audit.json').read_text())
    byte_counts={name:sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())
                 for name,folder in [('native',root/native['output']),('dataset',output)]}
    total_time=sum(batches.values())+pilot['elapsed_seconds']
    storage_ok=sum(byte_counts.values())<=cfg['limits']['artifact_bytes']; time_ok=total_time<=3600
    report={'metadata_optimum_checks':checks,'independent_full_move_sets':move_states,
            'training_rows':{k:len(v) for k,v in splits.items()},'confirmation_structural_rows':len(items),
            'teacher_seconds_including_pilot':total_time,'batch_seconds':batches,'artifact_bytes':byte_counts,
            'resource_gates':{'teacher_time':time_ok,'artifact_storage':storage_ok},'model_asset_hashes_verified':True,
            'input_check_sha256':sha256_file(output/'input-check.json'),
            'code_sha256':sha256_file(__import__('pathlib').Path(__file__)),
            'new_training':False,'confirmation_teacher_or_candidate_scored':False}
    if not storage_ok or not time_ok: raise ValueError('resource gate exceeded')
    write_json(output/'additional-audit.json',report); return report
