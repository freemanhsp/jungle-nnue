"""Saved transport/row/protection audit and training-input checks without fitting."""
from collections import Counter, defaultdict
import json
import math
from .development import sha256_file
from .standard_dataset import (family, inputs, native_config, protected_families, read_batch,
                               request, retained, split_plan, verify_generation)
from .standard_teacher_verification import check_pv
from .supervision_study import committed_config
from ..engine.context import observation
from ..engine.game import Game
from ..engine.rules import Position
from ..engine.teacher import native_state, write_json
from ..engine.teacher_v2 import audit as audit_teacher, batch
from ..engine.verification import independent_outcome, independent_play


def independently_label(res):
    side=res['state']['side']; winner=res['winner']
    if winner is not None: return [float(winner==side),float(winner==-side),float(winner==0)]
    white=res['search_stages'][0]['values']['white_wld']
    return [white[0],white[1],white[2]] if side==-1 else [white[1],white[0],white[2]]


def stability(root,protocol):
    cfg=committed_config(root,protocol); inputs(root,cfg); output=root/cfg['output']
    package=json.loads((output/'expanded-package.json').read_text()); candidates={c['id']:c for c in package['candidates']}
    episodes={e['id']:e for e in package['games']}; decisions=json.loads((output/'prepared/decisions.json').read_text())
    chosen=sorted((d for d in decisions if d['gap']>=.05 and d['all_children_nonterminal']),key=lambda d:d['parent_id'])[:6]
    requests=[]; pairs=[]
    for d in chosen:
        order=sorted(range(len(d['children'])),key=lambda i:d['parent_utilities'][i]); ids=[d['children'][order[0]],d['children'][order[-1]]]
        pairs.append({'parent_id':d['parent_id'],'ids':ids,'utilities64':[d['parent_utilities'][order[0]],d['parent_utilities'][order[-1]]]})
        for identifier in ids:
            c=candidates[identifier]; requests.append(request(c,episodes[c['episode_id']],'root',32))
    teacher=native_config(root,cfg); result,rows=batch(root,teacher,cfg['teacher_batch_name']+'-stability',requests,cfg['limits']['stability_seconds'])
    if not result['complete']: raise ValueError('stability native incomplete')
    by_id={r['id']:r for r in rows}
    for pair in pairs:
        values=[independently_label(by_id[i]) for i in pair['ids']]; utilities=[w[1]-w[0] for w in values]
        pair.update(utilities32=utilities,ordering_kept=utilities[1]>utilities[0],
                    max_utility_shift=max(abs(a-b) for a,b in zip(utilities,pair['utilities64'])))
    report={'pairs':pairs,'requests':len(requests),'ordering_kept':sum(p['ordering_kept'] for p in pairs),
            'elapsed_seconds':result['elapsed_seconds'],'batch_path':teacher['output']+'/'+cfg['teacher_batch_name']+'-stability',
            'batch_sha256':sha256_file(root/teacher['output']/(cfg['teacher_batch_name']+'-stability')/'result.json'),
            'scope':'observed train/dev diagnostic only, first six metadata IDs with gap>=.05; extreme64 pair selected, no general stability claim'}
    write_json(output/'stability.json',report); return report


def audit(root,protocol):
    cfg=committed_config(root,protocol); inputs(root,cfg); output=root/cfg['output']
    package=json.loads((output/'expanded-package.json').read_text()); turns=verify_generation(package)
    plan=split_plan(package['games'],package['candidates'],protected_families(root,cfg),cfg['generation']['public_prefix_plies'])
    if plan!=package['split_plan']: raise ValueError('saved split plan differs')
    episodes={e['id']:e for e in package['games']}; candidates={c['id']:c for c in package['candidates']}
    games={e['id']:Game.replay(e['log']) for e in package['games']}; responses={}; pv_count=0; replay_count=0; response_count=0
    for name in ('anchors','children','stability'):
        binding=json.loads((output/(name+'-binding.json' if name!='stability' else 'stability.json')).read_text())
        reqs,rs,result=read_batch(root,binding)
        if name!='stability':
            expected_package='package.json' if name=='anchors' else 'expanded-package.json'
            if binding['package_sha256']!=sha256_file(output/expected_package): raise ValueError('batch package binding differs')
        for req,res in zip(reqs,rs):
            c=candidates[req['id']]; ep=episodes[c['episode_id']]
            if ep['role']=='confirmation': raise ValueError('confirmation was scored')
            expected=request(c,ep,'recommend' if name=='anchors' else 'root',32 if name=='stability' else 64)
            if req!=expected: raise ValueError('teacher request lineage differs')
            audit_teacher(req,res); response_count+=1
            # Trajectory states have already been checked by the all-target independent rule implementation.
            states=games[ep['id']].positions[:c['slot']+1]
            if c['kind']!='anchor': states=states+[Position.from_dict(independent_play(states[-1].to_dict(),c['move']))]
            if len(res['replay'])!=len(states)-1: raise ValueError('replay length differs')
            for before,after,move,row in zip(states,states[1:],req['moves'],res['replay']):
                if row!={'selected':native_state(before,move[0]),'completed':native_state(after)}:
                    raise ValueError('independently certified history differs')
                replay_count+=1
            if res['state']!=native_state(states[-1]) or res['winner']!=(independent_outcome(c['position']) or {}).get('winner'):
                raise ValueError('independent final state/terminal differs')
            if res['chosen_move'] is not None: independent_play(c['position'],res['chosen_move'])
            for stage in res['search_stages']:
                source=-1 if stage['stage']==0 else res['search_stages'][0]['chosen_square']
                for row in stage['analysis']:
                    check_pv(c['position'],source,row['pv_halfmoves']); pv_count+=len(row['pv_halfmoves'])
            if name!='stability': responses[c['id']]=res
    manifest=json.loads((output/'prepared/manifest.json').read_text()); rows=[]
    if manifest['package_sha256']!=sha256_file(output/'expanded-package.json'): raise ValueError('manifest package changed')
    for split,item in manifest['splits'].items():
        path=root/item['path']
        if sha256_file(path)!=item['sha256'] or path.stat().st_size!=item['bytes']: raise ValueError('split changed')
        selected=[json.loads(line) for line in path.read_text().splitlines()]
        if len(selected)!=item['rows']: raise ValueError('row count differs')
        rows+=selected
    expected_ids={c['id'] for c in retained(package)}
    if len(rows)!=len({r['id'] for r in rows}) or {r['id'] for r in rows}!=expected_ids: raise ValueError('row membership differs')
    masses=defaultdict(float); kind_masses=defaultdict(float)
    for row in rows:
        c=candidates[row['id']]; p=Position.from_dict(c['position']); a=plan['assignments'][c['episode_id']]
        obs=observation(p,check_terminal=False)
        if any(row[k]!=v for k,v in obs.items()) or row['position']!=p.to_dict() or row['board_family']!=family(p):
            raise ValueError('model input differs from complete position')
        if row['target_wld']!=independently_label(responses[row['id']]) or row['split']!=a['role'] or row['group_id']!=a['group_id']:
            raise ValueError('label/perspective/group differs')
        if not math.isfinite(row['weight']) or row['weight']<=0: raise ValueError('invalid training weight')
        masses[row['group_id']]+=row['weight']
        kind_masses[(row['episode_id'],'anchor' if row['sample_kind']=='anchor' else 'branch')]+=row['weight']
    if any(abs(m-1)>1e-12 for m in masses.values()): raise ValueError('unequal component total mass')
    for episode in {r['episode_id'] for r in rows}:
        if abs(kind_masses[(episode,'anchor')]-kind_masses[(episode,'branch')])>1e-12:
            raise ValueError('natural/branch mass differs')
    decisions=json.loads((output/'prepared/decisions.json').read_text())
    if sha256_file(output/'prepared/decisions.json')!=manifest['decisions_sha256']: raise ValueError('decisions changed')
    by_id={r['id']:r for r in rows}
    for d in decisions:
        utilities=[by_id[i]['target_wld'][1]-by_id[i]['target_wld'][0] for i in d['children']]
        if d['parent_utilities']!=utilities or d['gap']!=max(utilities)-min(utilities): raise ValueError('decision perspective differs')
    stability_report=json.loads((output/'stability.json').read_text()); generation=json.loads((output/'generation.json').read_text())
    gates={'components':all(plan['roles'][r]['components']>=n for r,n in cfg['gates']['min_components'].items()),
           'labeled_rows':len(rows)>=cfg['gates']['min_rows'],'decision_groups':len(decisions)>=cfg['gates']['min_decisions'],
           'position_discrimination':sum(d['gap']>=.05 and d['all_children_nonterminal'] for d in decisions)>=cfg['gates']['min_informative_decisions'],
           'sparse_coverage':any(sum(v!=0 for v in r['position']['board'])<=8 for r in rows),
           'complete_terminal_coverage':len(generation['terminals'])>0 and sum(r['teacher']['visits']==0 for r in rows)>0,
           'local_budget_stability':bool(stability_report['pairs']) and all(p['ordering_kept'] for p in stability_report['pairs']),
           'split_and_history_audit':True,'new_training_not_started':True}
    report={'response_count':response_count,'independent_generation_turns':turns,'certified_replayed_turns':replay_count,
            'independent_pv_halfmoves':pv_count,'rows_audited':len(rows),'gates':gates,'ready_for_user_review':all(gates.values()),
            'manifest_sha256':sha256_file(output/'prepared/manifest.json'),'protocol_sha256':sha256_file(protocol),
            'new_training':False,'confirmation_teacher_scored':False,'confirmation_candidate_predicted':False}
    write_json(output/'audit.json',report); return report
