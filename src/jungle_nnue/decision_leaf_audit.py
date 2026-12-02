"""Observed search-leaf coverage and exact two-ply terminal diagnostics."""
import json
import time

from .data.standard_training_inputs import load
from .data.standard_dataset import family
from .data.supervision_study import committed_config, provenance
from .engine.context import observation
from .engine.decision_verification import TerminalProof
from .engine.rules import Position
from .engine.teacher import write_json
from .engine.verification import independent_play, independent_outcome
from .features import extract_features
from .method_transfer import bindings, Evaluator


def run(root,protocol):
    cfg=committed_config(root,protocol);bindings(root,cfg);output=root/cfg['output'];output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();proof=TerminalProof(started+cfg['seconds'])
    cases=json.loads((root/cfg['inputs']['root_cases']['path']).read_text());tables=json.loads((root/cfg['inputs']['root_tables']['path']).read_text())
    freeze=json.loads((root/cfg['inputs']['old_freeze']['path']).read_text());rank=json.loads((root/cfg['inputs']['rank_result']['path']).read_text())
    models={'C':Evaluator(root,next(m for m in freeze['models'] if m['condition']=='scale-C' and m['seed']==1729)),
            'C-rank':Evaluator(root,next(m for m in rank['trials'] if m['seed']==1729))}
    manifest=json.loads((root/cfg['inputs']['manifest']['path']).read_text());train=load(root,manifest)['train']
    levels=json.loads((root/cfg['inputs']['levels']['path']).read_text());train=[r for r in train if r['group_id'] in levels['C']]
    support=set(i for r in train for i in extract_features(r).active_ids);families={family(Position.from_dict(r['position'])) for r in train}
    rows=[];excluded=0
    for case in cases:
        table=next(t for t in tables if t['case']==case['id'] and t['evaluator']=='C' and t['depth']==2)
        selected=next(r for r in table['rows'] if r['move']==case['source_search']['move']);p=case['position']
        for move in selected['pv']:p=independent_play(p,move)
        if independent_outcome(p) is not None:
            excluded+=1;continue
        if len(selected['pv'])!=2 or p['side']!=case['position']['side']:
            raise ValueError('leaf is not a complete two-ply evaluation')
        obs=observation(Position.from_dict(p),check_terminal=False);active=set(extract_features(obs).active_ids)
        probabilities={name:e.model.predict(obs) for name,e in models.items()}
        scores={name:w[0]-w[1] for name,w in probabilities.items()}
        if abs(scores['C']-selected['value'])>1e-10:raise ValueError('saved C leaf evaluation not reproduced')
        loss=proof.can_force(p,-p['side'],2);win=proof.can_force(p,p['side'],2)
        if loss and win:raise ValueError('contradictory terminal proof')
        rows.append({'case':case['id'],'kind':case['kind'],'parent_ply':case['slot'],'position':p,'source_PV':selected['pv'],
                     'forced_loss_within_two_more_plies':loss,'forced_win_within_two_more_plies':win,
                     'probabilities':probabilities,'scores':scores,'unseen_piece_square_ids':sorted(active-support),
                     'active_piece_square_count':len(active),'TRAIN_board_family_seen':family(Position.from_dict(p)) in families})
    summary={}
    for name in models:
        forced=[r for r in rows if r['forced_loss_within_two_more_plies']]
        summary[name]={'forced_loss_leaves':len(forced),'positive_scores_on_forced_loss':sum(r['scores'][name]>0 for r in forced),
                       'mean_loss_probability_on_forced_loss':sum(r['probabilities'][name][1] for r in forced)/len(forced) if forced else None,
                       'minimum_loss_probability_on_forced_loss':min((r['probabilities'][name][1] for r in forced),default=None)}
    result={**provenance(root,protocol),'rows':rows,'summary':summary,'nonterminal_leaves':len(rows),'terminal_leaves_excluded':excluded,
            'leaves_with_unseen_piece_square':sum(bool(r['unseen_piece_square_ids']) for r in rows),'proof_states':proof.states,
            'elapsed_seconds':time.perf_counter()-started,'model_selection_performed':False,'teacher_called':False,
            'scope':'fixed observed C-PV leaves; exact bounded tactical and coverage diagnosis only, not fresh strength comparison'}
    write_json(output/'result.json',result);return result
