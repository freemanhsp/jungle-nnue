"""Audit a source-engine PV prefix ending at an immobile piece selection.

Upstream permits selecting any friendly piece, followed only by surrender if
it has no legal destination. Analysis PVs may stop after that halfmove. Original
transport bytes remain untouched; the forced surrender is appended to a copy
solely to use the frozen stricter complete-action auditor.
"""
import copy

from ..engine.teacher_v2 import audit
from ..engine.verification import independent_moves, independent_outcome, independent_play


def complete_prefix(position, source, halfmoves):
    p=position
    for index,square in enumerate(halfmoves):
        if square==-1:
            return halfmoves,False  # Frozen auditor checks surrender position and suffix.
        if type(square) is not int or independent_outcome(p) is not None:
            return halfmoves,False
        moves=independent_moves(p)
        if source==-1:
            if not 0<=square<63 or p['board'][square]*p['side']<=0:
                return halfmoves,False
            if not any(s==square for s,t in moves) and index==len(halfmoves)-1:
                return [*halfmoves,-1],True
            source=square
        else:
            p=independent_play(p,[source,square]);source=-1
    return halfmoves,False


def audited_copy(req,res):
    derived=copy.deepcopy(res);p=req['initial']
    for move in req['moves']:p=independent_play(p,move)
    changes=[]
    for stage in derived.get('search_stages',[]):
        source=-1 if stage['stage']==0 else derived['search_stages'][0]['chosen_square']
        for index,row in enumerate(stage['analysis']):
            completed,changed=complete_prefix(p,source,row['pv_halfmoves'])
            if changed:
                changes.append({'stage':stage['stage'],'analysis_index':index,'saved_prefix':row['pv_halfmoves'],
                                'forced_audit_completion':completed,'claim':'completion inferred for audit only; not an observed PV move'})
                row['pv_halfmoves']=completed
    audited=audit(req,derived,independent=True)
    return derived,changes,audited
