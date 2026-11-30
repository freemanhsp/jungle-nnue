"""Bounded frozen CNN common-search cost pilot and paired development games."""
from collections import Counter
import json
from pathlib import Path
import platform
import random
import statistics
import subprocess
import time
import numpy as np
import torch
from ..data.development import sha256_file
from ..data.supervision_study import committed_config
from ..paired_training import build_tensors, numpy_probabilities, CNN_SCHEMA
from .cnn import FrozenCNN
from .context import observation
from .depth_match import deep_accepted
from .diagnostic import load_evaluators, opening_games, position_repeats
from .game import Game, position_hash
from .rules import Position, initial_position, legal_moves, adjudicate, play
from .search import search
from .teacher import checked_request, write_json

CNN='cnn-h64-soft';F1='f1-h64-soft';HAND='handcrafted'


def inputs(root,cfg):
    for item in cfg['inputs'].values():
        if sha256_file(root/item['path'])!=item['sha256']:raise ValueError('frozen CNN input changed')
    freeze=json.loads((root/cfg['inputs']['freeze']['path']).read_text())
    if cfg['cnn']!=next(m for m in freeze['models'] if m['condition']==CNN and m['seed']==1729):
        raise ValueError('CNN freeze binding differs')
    prior=json.loads((root/cfg['inputs']['prior_result']['path']).read_text())
    for path,expected in prior['code_sha256'].items():
        if sha256_file(root/path)!=expected:raise ValueError('preserve frozen rules/search: '+path)
    torch.set_num_threads(1)
    models=load_evaluators(root,json.loads((root/cfg['inputs']['exports']['path']).read_text()))
    models[CNN]=FrozenCNN.load(root,cfg['cnn'])
    return models


def provenance(root,protocol):
    files=[*sorted((root/'src/jungle_nnue/engine').glob('*.py')),root/'src/jungle_nnue/paired_training.py',
           root/'src/jungle_nnue/features.py',root/'src/jungle_nnue/inference.py']
    return {'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
            'protocol_path':protocol.relative_to(root).as_posix(),'protocol_sha256':sha256_file(protocol),
            'code_sha256':{p.relative_to(root).as_posix():sha256_file(p) for p in files},
            'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
                           'platform':platform.platform(),'torch_threads':torch.get_num_threads()}}


def probe(root,protocol):
    cfg=committed_config(root,protocol);models=inputs(root,cfg);output=root/cfg['output'];output.mkdir(parents=True)
    folder=output/'probe';folder.mkdir()
    states=[checked_request(r).position for r in json.loads((root/cfg['inputs']['teacher_cases']['path']).read_text())]
    states=[p for p in states if adjudicate(p) is None]
    p=initial_position();rng=random.Random(cfg['forward_seed'])
    for _ in range(64):
        states.append(p);p=play(p,rng.choice(legal_moves(p)))
        if adjudicate(p) is not None:p=initial_position()
    cnn=models[CNN]
    rows=[{**observation(p),'target_wld':[1.,0.,0.],'weight':1.} for p in states]
    data,_,_=build_tensors(rows,CNN_SCHEMA)
    expected=numpy_probabilities(cnn.model,data)
    actual=np.asarray([cnn.probabilities(p) for p in states])
    difference=float(np.max(np.abs(expected-actual)))
    if difference>1e-10:raise ValueError('new CNN input/forward differs from original independent NumPy path')
    write_json(folder/'forward.json',{'states':[p.to_dict() for p in states],
                                     'probabilities':actual.tolist(),'independent_probabilities':expected.tolist()})
    timings={}
    for label in (CNN,F1,HAND):
        repetitions=[]
        for _ in range(3):
            start=time.perf_counter()
            for p in states:models[label](p)
            repetitions.append((time.perf_counter()-start)/len(states))
        timings[label]={'seconds_per_call':repetitions,'median':statistics.median(repetitions)}
    openings=[g.to_dict() for g in opening_games(cfg)]
    write_json(folder/'openings.json',{'games':openings})
    selected=[Game.replay(o).position for o in openings]+states[:4]
    search_rows=[];start=time.perf_counter();deadline=start+cfg['probe_seconds']
    for depth in (2,4):
        for index,p in enumerate(selected):
            for label in (CNN,F1,HAND):
                remaining=deadline-time.perf_counter()
                if remaining<=0:raise ValueError('CNN cost pilot exceeded budget')
                result=search(p,models[label],max_depth=depth,max_nodes=250000,time_limit=min(30,remaining))
                row={'depth':depth,'case':index,'evaluator':label,'position':p.to_dict(),'search':result.to_dict()}
                search_rows.append(row)
                print('probe',depth,index,label,round(result.seconds,4),result.completed_depth,flush=True)
    estimates={}
    for depth in (2,4):
        rows=[r for r in search_rows if r['depth']==depth]
        complete=all(deep_accepted(r['search'],depth) for r in rows)
        medians={label:statistics.median(r['search']['seconds'] for r in rows if r['evaluator']==label) for label in (CNN,F1,HAND)}
        # Each label participates in eight games, at most 200 of its turns per game.
        estimate=sum(medians.values())*8*200*cfg['forecast_safety_factor']
        estimates[str(depth)]={'complete':complete,'median_seconds':medians,'forecast_12_games_seconds':estimate}
    chosen=4 if estimates['4']['complete'] and estimates['4']['forecast_12_games_seconds']<=cfg['match_seconds'] else 2
    if not estimates[str(chosen)]['complete'] or estimates[str(chosen)]['forecast_12_games_seconds']>cfg['match_seconds']:
        raise ValueError('no common completed depth fits the frozen budget')
    result={'schema':'jungle-cnn-search-probe-v1',**provenance(root,protocol),
            'forward_checks':len(states),'forward_max_error':difference,'forward_sha256':sha256_file(folder/'forward.json'),
            'timings':timings,'openings_sha256':sha256_file(folder/'openings.json'),'search_rows':search_rows,
            'cost_seconds':time.perf_counter()-start,'estimates':estimates,'chosen_common_depth':chosen,
            'new_training':False,'old_D_E_opened':False}
    write_json(folder/'result.json',result);return result


def summarize(games,pairs):
    summary={}
    for first,second in pairs:
        rows=[g for g in games if g['pair']==[first,second] and g['complete']]
        scores=[.5 if g['result']['winner']==0 else float((g['black']==first)==(g['result']['winner']==1)) for g in rows]
        summary[first+' / '+second]={'games':len(rows),'wins':scores.count(1.),'draws':scores.count(.5),
                                     'losses':scores.count(0.),'score_fraction':sum(scores)/len(scores) if scores else None}
    return summary


def play_game(opening,black,white,models,settings,deadline,node_remaining,checkpoint=None):
    game=Game.replay(opening);turns=[];rejected=None;reason=None;used=0
    def record():
        return {'schema':'jungle-cnn-common-game-v1','black':black,'white':white,'log':game.to_dict(),
                'opening_plies':len(opening['moves']),'opening_sha256':position_hash(Position.from_dict(opening['final'])),
                'turns':turns,'rejected_search':rejected,'stop_reason':reason,
                'complete':adjudicate(game.position) is not None,'board_side_repeats':position_repeats(game)}
    while adjudicate(game.position) is None:
        remaining=deadline-time.perf_counter()
        if remaining<=0 or used>=node_remaining:
            reason='batch_budget';break
        p=game.position;label=black if p.side==1 else white
        limits={**settings,'max_nodes':min(settings['max_nodes'],node_remaining-used),
                'time_limit':min(settings['time_limit'],remaining)}
        s=search(p,models[label],**limits);used+=s.nodes
        row={'ply_before':p.ply,'side':p.side,'evaluator':label,'position_sha256':position_hash(p),
             'limits':limits,'search':s.to_dict()}
        if not deep_accepted(s,settings['max_depth']):
            rejected=row;reason='incomplete_depth';break
        if s.move not in legal_moves(p):raise ValueError('CNN common search chose illegal move')
        turns.append(row);game.push(s.move)
        if checkpoint and len(turns)%25==0:checkpoint(record())
    return record(),used


def run(root,protocol):
    cfg=committed_config(root,protocol);models=inputs(root,cfg)
    cost=json.loads((root/cfg['inputs']['cost']['path']).read_text())
    if cfg['search']['max_depth']!=cost['chosen_common_depth']:raise ValueError('common depth differs from pilot choice')
    openings=json.loads((root/cfg['inputs']['openings']['path']).read_text())['games']
    output=root/cfg['match_output'];output.mkdir(parents=True)
    deadline=time.perf_counter()+cfg['match_seconds'];start=time.perf_counter();used=0;games=[]
    for pair_index,(first,second) in enumerate(cfg['pairs']):
        for index,opening in enumerate(openings):
            for swap in (0,1):
                identifier=f'pair{pair_index}-opening{index}-swap{swap}';path=output/(identifier+'.json')
                black,white=(first,second) if swap else (second,first)
                def checkpoint(record):
                    write_json(path,{**record,'id':identifier,'pair':[first,second],'opening_index':index,'swap':swap})
                    print(identifier,'turns',len(record['turns']),'batch seconds',round(time.perf_counter()-start,1),flush=True)
                record,nodes=play_game(opening,black,white,models,cfg['search'],deadline,cfg['match_nodes']-used,checkpoint)
                used+=nodes;record.update(id=identifier,pair=[first,second],opening_index=index,swap=swap)
                write_json(path,record)
                item={'id':identifier,'pair':[first,second],'opening_index':index,'swap':swap,
                      'path':path.relative_to(root).as_posix(),'sha256':sha256_file(path),'black':black,'white':white,
                      'complete':record['complete'],'result':record['log']['result'],'turns':len(record['turns']),
                      'nodes':nodes,'seconds':sum(t['search']['seconds'] for t in record['turns']),
                      'completed_depth_counts':dict(Counter(str(t['search']['completed_depth']) for t in record['turns']))}
                games.append(item);print(identifier,item['result'],flush=True)
                write_json(output/'progress.json',{'games':games,'nodes':used})
                if not record['complete']:break
            if not games[-1]['complete']:break
        if not games[-1]['complete']:break
    result={'schema':'jungle-cnn-common-search-result-v1',**provenance(root,protocol),'protocol':cfg,
            'complete':len(games)==12 and all(g['complete'] for g in games),'games':games,'nodes':used,
            'elapsed_seconds':time.perf_counter()-start,'summary':summarize(games,cfg['pairs']),
            'new_training':False,'old_D_E_opened':False,
            'artifact_bytes':sum(p.stat().st_size for p in (root/cfg['output']).rglob('*') if p.is_file())}
    if result['artifact_bytes']>cfg['artifact_bytes']:raise ValueError('CNN artifacts exceed budget')
    write_json(output/'result.json',result);return result
