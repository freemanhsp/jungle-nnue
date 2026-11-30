"""Strict train/dev-only soft-target loading; exact terminals remain audit material."""
from collections import Counter
import json
import math
from .development import sha256_file
from ..engine.context import observation
from ..engine.rules import Position, adjudicate


def load(root,manifest):
    if manifest['schema']!='jungle-standard-teacher-manifest-v1' or set(manifest['splits'])!={'train','dev'}:
        raise ValueError('training loader accepts train/dev only')
    output={}
    for split,item in manifest['splits'].items():
        path=root/item['path']
        if sha256_file(path)!=item['sha256'] or path.stat().st_size!=item['bytes']: raise ValueError('split manifest mismatch')
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        if len(rows)!=item['rows']: raise ValueError('row count mismatch')
        selected=[]
        for row in rows:
            p=Position.from_dict(row['position']); obs=observation(p,check_terminal=False)
            if row['dataset_schema']!='jungle-standard-teacher-row-v1' or row['split']!=split or any(row[k]!=v for k,v in obs.items()):
                raise ValueError('unsupported or inconsistent training observation')
            w=row['target_wld']
            if len(w)!=3 or any(not math.isfinite(v) or not 0<=v<=1 for v in w) or abs(sum(w)-1)>1e-6:
                raise ValueError('invalid soft target')
            if adjudicate(p) is None: selected.append(dict(row))
        # Search adjudicates terminals exactly; exclude them from optimization and model-only metrics.
        sizes=Counter((r['episode_id'],'anchor' if r['sample_kind']=='anchor' else 'branch') for r in selected)
        episodes={r['episode_id']:r['group_id'] for r in selected}; components=Counter(episodes.values())
        for row in selected:
            category='anchor' if row['sample_kind']=='anchor' else 'branch'
            kinds=sum((row['episode_id'],k) in sizes for k in ('anchor','branch'))
            row['weight']=1/kinds/sizes[(row['episode_id'],category)]/components[row['group_id']]
        output[split]=selected
    if {r['group_id'] for r in output['train']}&{r['group_id'] for r in output['dev']}:
        raise ValueError('train/dev component overlap')
    return output
