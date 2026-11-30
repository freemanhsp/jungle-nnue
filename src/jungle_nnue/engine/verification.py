"""Independent all-target rule/replay and exhaustive-search audit of saved games."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from ..data.development import sha256_file
from .evaluation import FrozenEvaluator, handcrafted
from .rules import Position
from .search import MATE


def digest(record):
    return hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def independent_moves(p):
    # Deliberately scan all source/target pairs, without the engine's generator or can_capture.
    board,side=p['board'],p['side']
    water={y*7+x for y in (3,4,5) for x in (1,2,4,5)}
    den={1:59,-1:3}
    traps={1:{52,58,60},-1:{10,2,4}}
    result=[]
    for s,a in enumerate(board):
        if a*side<=0: continue
        for t,b in enumerate(board):
            if t==den[side] or b*side>0: continue
            dx,dy=t%7-s%7,t//7-s//7
            if (dx and dy) or (not dx and not dy): continue
            if abs(dx)+abs(dy)!=1:
                if abs(a) not in (6,7) or s in water or t in water: continue
                step=(1 if dx>0 else -1) if dx else (7 if dy>0 else -7)
                path=list(range(s+step,t,step))
                if not path or any(i not in water or board[i] for i in path): continue
            if t in water and abs(a)!=1: continue
            if b:
                if (t in water and s not in water) or (abs(a)==1 and s in water and t not in water): continue
                if t not in traps[side] and not (abs(a)==1 and abs(b)==8):
                    if abs(a)<abs(b) or (abs(a)==8 and abs(b)==1): continue
            result.append((s,t))
    return result


def independent_outcome(p):
    board,rules=p['board'],p['rules']
    if board[3]>0: return {'winner':1,'reason':'den'}
    if board[59]<0: return {'winner':-1,'reason':'den'}
    if rules['max_plies'] and p['ply']>=rules['max_plies']: return {'winner':0,'reason':'max_plies'}
    if rules['max_no_capture'] and p['no_capture']>=rules['max_no_capture']: return {'winner':0,'reason':'no_capture'}
    if not independent_moves(p): return {'winner':-p['side'],'reason':'no_moves'}
    return None


def independent_play(p,move):
    if independent_outcome(p) is not None or tuple(move) not in independent_moves(p):
        raise ValueError('independent replay found illegal move')
    s,t=move
    board=p['board'].copy()
    captured=bool(board[t])
    board[t],board[s]=board[s],0
    return {**p,'board':board,'side':-p['side'],'ply':p['ply']+1,
            'no_capture':0 if captured else p['no_capture']+1}


def replay(log):
    p=log['initial']
    Position.from_dict(p)
    states=[p]
    for row in log['moves']:
        p=independent_play(p,row['move'])
        if digest(p)!=row['position_sha256']:
            raise ValueError('independent position hash mismatch')
        states.append(p)
    if p!=log['final'] or independent_outcome(p)!=log['result']:
        raise ValueError('independent final adjudication mismatch')
    return states


def exhaustive(p,depth,evaluator,distance=0):
    terminal=independent_outcome(p)
    if terminal is not None:
        value=0. if not terminal['winner'] else (MATE-distance)*terminal['winner']*p['side']
        return value,set()
    if not depth: return evaluator(Position.from_dict(p)),set()
    values={move:-exhaustive(independent_play(p,move),depth-1,evaluator,distance+1)[0]
            for move in independent_moves(p)}
    value=max(values.values())
    return value,{move for move,v in values.items() if abs(v-value)<1e-12}


def verify(root: Path, run_path: Path, export_manifest: Path, output: Path) -> dict:
    if output.exists(): raise ValueError('preserve previous verification')
    result=json.loads((run_path/'result.json').read_text())
    config=result['protocol']
    if (sha256_file(root/result['protocol_path'])!=result['protocol_sha256'] or
            sha256_file(export_manifest)!=result['export_manifest_sha256']):
        raise ValueError('protocol or export manifest changed')
    for name,sha in result['code_sha256'].items():
        if sha256_file(root/name)!=sha: raise ValueError('run implementation changed')
    models={'handcrafted':handcrafted}
    for item in json.loads(export_manifest.read_text())['models']:
        models[item['condition']]=FrozenEvaluator.load(root/item['path'],item['sha256'])
    for key in ('openings','tactics'):
        if sha256_file(root/result[key+'_path'])!=result[key+'_sha256']:
            raise ValueError('saved diagnostic input changed')
    openings=json.loads((root/result['openings_path']).read_text())['games']
    for index,log in enumerate(openings):
        states=replay(log)
        rng=random.Random(config['opening_seed']+index)
        p=states[0]
        for state in states[1:]:
            p=independent_play(p,rng.choice(independent_moves(p)))
            if p!=state: raise ValueError('opening differs from predeclared RNG recipe')
        if len(states)-1!=config['opening_lengths'][index]: raise ValueError('opening length changed')
    tactics=json.loads((root/result['tactics_path']).read_text())['rows']
    cases={c['id']:c for c in config['cases']}
    max_error=0.
    confirmed=0
    for row in tactics:
        case=cases[row['case']]
        actual=row['search']
        value,best=exhaustive(case['position'],actual['completed_depth'],models[row['evaluator']])
        if actual['nodes']>config['tactical_nodes'] or tuple(actual['move']) not in best:
            raise ValueError('tactical search differs from independent exhaustive optimum')
        max_error=max(max_error,abs(value-actual['value']))
        matches=actual['move'] in case['best_moves']
        if matches!=row['matches_expected']: raise ValueError('tactical success was misreported')
        if actual['completed_depth']>=case['required_depth']:
            confirmed+=1
            if not matches: raise ValueError('known tactical solution missed with sufficient complete depth')
    expected_ids={f'pair{i}-opening{j}-swap{k}' for i in range(len(config['pairs']))
                  for j in range(len(openings)) for k in (0,1)}
    if result['complete'] and {g['id'] for g in result['games']}!=expected_ids:
        raise ValueError('paired game inventory differs')
    totals=defaultdict(Counter)
    node_total=ply_total=repeated=missed=0
    all_depths=Counter()
    trace_checks=0
    for item in result['games']:
        if sha256_file(root/item['path'])!=item['sha256']: raise ValueError('game file changed')
        record=json.loads((root/item['path']).read_text())
        states=replay(record['log'])
        opening=openings[record['opening_index']]
        offset=len(opening['moves'])
        if (record['log']['initial']!=opening['initial'] or record['log']['moves'][:offset]!=opening['moves'] or
                digest(states[offset])!=record['opening_sha256']):
            raise ValueError('game opening does not match paired recipe')
        if len(states)-1-offset!=len(record['turns']): raise ValueError('search/log move counts differ')
        depths=Counter()
        nodes=0
        avoidable=[]
        for index,turn in enumerate(record['turns']):
            p=states[offset+index]
            s=turn['search']
            label=record['black'] if p['side']==1 else record['white']
            if (turn['side']!=p['side'] or turn['evaluator']!=label or turn['ply_before']!=p['ply'] or
                    s['move']!=record['log']['moves'][offset+index]['move'] or
                    not 0<=s['evaluations']<=s['nodes']<=config['search']['max_nodes'] or
                    not 0<=s['completed_depth']<=config['search']['max_depth']):
                raise ValueError('saved search statistics/state interface inconsistent')
            pv=p
            for move in s['pv']:
                pv=independent_play(pv,move)
                trace_checks+=1
            if not s['pv'] or s['pv'][0]!=s['move']: raise ValueError('PV differs from chosen move')
            child=states[offset+index+1]
            den=59 if p['side']==1 else 3
            if independent_outcome(child) is None and any(m[1]==den for m in independent_moves(child)):
                safe=[]
                for alt in independent_moves(p):
                    nxt=independent_play(p,alt)
                    end=independent_outcome(nxt)
                    if ((end is not None and end['winner'] in (0,p['side'])) or
                            (end is None and not any(m[1]==den for m in independent_moves(nxt)))):
                        safe.append(list(alt))
                if safe:
                    avoidable.append({'ply':p['ply'],'side':p['side'],'chosen':s['move'],'safe_alternatives':safe})
            depths[str(s['completed_depth'])]+=1
            nodes+=s['nodes']
        count=Counter((tuple(p['board']),p['side']) for p in states)
        duplicates=sum(n-1 for n in count.values())
        if (dict(depths)!=item['completed_depth_counts'] or nodes!=item['nodes'] or
                duplicates!=record['board_side_repeats'] or duplicates!=item['board_side_repeats'] or
                avoidable!=record['avoidable_immediate_den'] or len(avoidable)!=item['avoidable_immediate_den']):
            raise ValueError('independent game diagnostics differ')
        outcome=independent_outcome(states[-1])
        if outcome!=item['result'] or (outcome is not None)!=item['complete']:
            raise ValueError('summary adjudication differs')
        pair=' / '.join(item['pair'])
        if outcome is not None:
            winner=outcome['winner']
            label='draw' if winner==0 else record['black'] if winner==1 else record['white']
            totals[pair][label]+=1
            totals[pair]['games']+=1
        ply_total+=len(record['turns']); node_total+=nodes; repeated+=duplicates; missed+=len(avoidable)
        all_depths.update(depths)
    if max_error>1e-12: raise ValueError('independent minimax score differs')
    summary={'schema':'jungle-engine-independent-verification-v1','result_sha256':sha256_file(run_path/'result.json'),
             'games_checked':len(result['games']),'complete':result['complete'],'turns_checked':ply_total,
             'pv_moves_checked':trace_checks,'total_nodes':node_total,'depth_counts':dict(all_depths),
             'board_side_repeats':repeated,'avoidable_immediate_den':missed,
             'tactical_rows_checked':len(tactics),'sufficient_depth_solutions':confirmed,
             'max_minimax_score_error':max_error,'paired_results':{k:dict(v) for k,v in totals.items()},
             'new_training':False,'old_e_opened':False,
             'scope':'all-target independent rules/replay/adjudication/PV; exhaustive tactical minimax, descriptive paired-game counts only'}
    output.write_text(json.dumps(summary,indent=2)+'\n')
    return summary
