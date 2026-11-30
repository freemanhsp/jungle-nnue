"""Post-selection budget diagnostic for the largest observed branch gaps."""
import json
from pathlib import Path
from .development import sha256_file
from .standard_teacher import label, provenance, request, run_native
from .standard_teacher_subset import inputs
from .standard_teacher_verification import check_response
from .supervision_study import committed_config
from ..engine.teacher import write_json


def sources(root,cfg):
    for item in cfg['inputs'].values():
        if sha256_file(root/item['path'])!=item['sha256']: raise ValueError('stability frozen input changed')
    subset_cfg=json.loads((root/cfg['inputs']['subset_protocol']['path']).read_text())
    original,package,*_=inputs(root,subset_cfg)
    analysis=json.loads((root/cfg['inputs']['analysis']['path']).read_text())
    pairs=sorted(analysis['branch_contrasts'],key=lambda c:(-c['abs_gap'],c['parent_id']))[:cfg['pairs']]
    cases={c['id']:c for c in package['candidates']}
    return original,analysis,pairs,[request(cases[c],32) for pair in pairs for c in pair['children']]


def run(root,protocol):
    cfg=committed_config(root,protocol); original,analysis,pairs,requests=sources(root,cfg)
    output=root/cfg['output']; output.mkdir(parents=True)
    batch=run_native(root,original,output/'batch',requests,cfg['seconds'])
    write_json(output/'execution.json',{**provenance(root,protocol),'stability_code_sha256':sha256_file(Path(__file__)),
               'selected_parents':[p['parent_id'] for p in pairs],'batch_sha256':sha256_file(output/'batch/result.json')})
    used=sum(p.stat().st_size for p in (root/'artifacts/runs/standard-teacher').rglob('*') if p.is_file())
    if used>50_000_000 or analysis['pilot_seconds']+analysis['main_seconds']+batch['elapsed_seconds']>660:
        raise ValueError('combined teacher diagnostic exceeds original envelope')
    return {'elapsed_seconds':batch['elapsed_seconds'],'status_counts':batch['status_counts']}


def analyze_verify(root,protocol):
    cfg=committed_config(root,protocol); original,analysis,pairs,requests=sources(root,cfg)
    output=root/cfg['output']; execution=json.loads((output/'execution.json').read_text())
    if execution['protocol_sha256']!=sha256_file(protocol) or execution['stability_code_sha256']!=sha256_file(Path(__file__)):
        raise ValueError('stability protocol/code changed')
    if execution['batch_sha256']!=sha256_file(output/'batch/result.json'): raise ValueError('stability batch changed')
    batch=json.loads((output/'batch/result.json').read_text())
    if [r['request'] for r in batch['records']]!=requests: raise ValueError('diagnostic request inventory changed')
    for i,attempt in enumerate(batch['attempts']):
        prefix=root/attempt['prefix']
        for suffix,h in attempt['sha256'].items():
            if sha256_file(prefix.with_suffix(suffix))!=h: raise ValueError('diagnostic transport changed')
        raw=[json.loads(s) for s in prefix.with_suffix('.responses.jsonl').read_text().splitlines() if s.strip()]
        if raw!=[r['response'] for r in batch['records'] if r['attempt']==i and r['response'] is not None]:
            raise ValueError('diagnostic native response changed')
    turns=pvs=0; labels={}
    for r in batch['records']:
        if r['status']!='ok': continue
        a,b=check_response(r['request'],r['response']); turns+=a; pvs+=b
        labels[r['request']['id']]=label(r)
    rows=[]; math_error=0.
    for pair in pairs:
        if any(c+'@32' not in labels for c in pair['children']): continue
        probabilities=[labels[c+'@32'] for c in pair['children']]
        values=[p[1]-p[0] for p in probabilities]; old=pair['mover_utilities']
        # Independently recover these same utilities directly from native absolute-white WLD.
        for c,value in zip(pair['children'],values):
            res=next(r['response'] for r in batch['records'] if r['request']['id']==c+'@32')
            w,l,_=res['search_stages'][0]['values']['white_wld']
            direct=(w-l)*res['state']['side']
            math_error=max(math_error,abs(direct-value))
        rows.append({'parent_id':pair['parent_id'],'children':pair['children'],'mover_utilities32':values,
                     'mover_utilities64':old,'gap32':abs(values[0]-values[1]),'gap64':pair['abs_gap'],
                     'ranking_changed':(values[0]>values[1])!=(old[0]>old[1]),
                     'max_child_utility_change':max(abs(a-b) for a,b in zip(values,old))})
    if math_error>1e-12: raise ValueError('diagnostic score perspective differs')
    if (output/'analysis.json').exists(): raise ValueError('preserve previous diagnostic')
    result={**execution,'pairs':rows,'elapsed_seconds':batch['elapsed_seconds'],'status_counts':batch['status_counts'],
            'teacher_history_turns':turns,'pv_halfmoves':pvs,'max_independent_math_error':math_error,
            'selection':'top three previously observed 64-budget gaps, exploratory stability diagnostic, not confirmation',
            'new_training':False,'old_D_E_opened':False}
    write_json(output/'analysis.json',result); return result
