"""Saved-probability arithmetic for actual outcomes and teacher consistency."""
from collections import defaultdict
import math


def score(rows, probabilities):
    if len(rows)!=len(probabilities) or not rows: raise ValueError('prediction population mismatch')
    totals=defaultdict(float); sums=defaultdict(lambda:defaultdict(float))
    for r,p in zip(rows, probabilities):
        if len(p)!=3 or any(not math.isfinite(v) or v<0 or v>1 for v in p) or abs(sum(p)-1)>1e-5:
            raise ValueError('invalid model probabilities')
        y,s,w=r['target_wld'],r['search_wld'],r['weight']
        log=[math.log(max(1e-12,v)) for v in p]
        ce=-sum(v*l for v,l in zip(y,log)); soft_ce=-sum(v*l for v,l in zip(s,log))
        entropy=-sum(v*math.log(v) for v in s if v>0)
        wl=p[0]-p[1]
        values={'hard_ce':ce,'accuracy':float(max(range(3),key=lambda c:p[c])==y.index(1)),
                'brier':sum((a-b)**2 for a,b in zip(y,p)),
                'hard_wl_mse':(wl-(y[0]-y[1]))**2,
                'soft_ce':soft_ce,'teacher_kl':soft_ce-entropy,
                'teacher_wl_mse':(wl-(s[0]-s[1]))**2}
        totals[r['group_id']]+=w
        for k,v in values.items(): sums[r['group_id']][k]+=w*v
    per_group={g:{k:v/totals[g] for k,v in values.items()} for g,values in sums.items()}
    group={k:sum(d[k] for d in per_group.values())/len(per_group) for k in next(iter(per_group.values()))}
    row={k:sum(d[k] for d in sums.values())/sum(totals.values()) for k in group}
    return {'group':group,'row':row,'rows':len(rows),'groups':len(totals)},per_group
