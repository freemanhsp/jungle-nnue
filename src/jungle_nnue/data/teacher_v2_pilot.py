"""Root-only equivalence and cost pilot on already observed development material."""
import json
from .development import sha256_file
from .supervision_study import committed_config
from ..engine.teacher import checked_sources, write_json
from ..engine.teacher_v2 import audit, batch, label


def run(root,protocol,gpu=False):
    cfg=committed_config(root,protocol); checked_sources(root,cfg)
    cases=json.loads((root/cfg['inputs']['cases']['path']).read_text())
    if not gpu:
        requests=[{**c,'visits':64,'mode':'root'} for c in cases]
    else:
        package=json.loads((root/cfg['inputs']['package']['path']).read_text())
        chosen=[next(c for c in package['candidates'] if c['id']==name) for name in cfg['pilot_ids']]
        base=[{'id':c['id'],'initial':c['history']['initial'],
               'moves':[m['move'] for m in c['history']['moves']]} for c in chosen]
        base+= [c for c in cases if c['id'] in cfg['gpu_case_ids']]
        requests=[{**c,'id':c['id']+'@'+mode,'visits':64,'mode':mode} for c in base for mode in ('root','recommend')]
    result,rows=batch(root,cfg,'gpu-pilot' if gpu else 'inspect',requests,cfg['pilot_seconds'] if gpu else 30,gpu)
    if not result['complete']: raise ValueError('native pilot incomplete; inspect saved transport')
    checks=[audit(r,s,gpu,independent=True) for r,s in zip(requests,rows)]
    report={'independent_audits':len(checks),'replayed_turns':sum(a['replayed_turns'] for a in checks),
            'pv_halfmoves':sum(a['pv_halfmoves_audited'] for a in checks),
            'batch_sha256':sha256_file(root/cfg['output']/('gpu-pilot' if gpu else 'inspect')/'result.json'),
            'elapsed_seconds':result['elapsed_seconds'],'gpu':gpu}
    if gpu:
        comparisons=[]
        for i in range(0,len(rows),2):
            a,b=rows[i:i+2]
            delta=max(abs(x-y) for x,y in zip(label(a),label(b)))
            if delta>1e-6: raise ValueError('root-only changes source label')
            if a['search_stages'] and a['search_stages'][0]['chosen_square']!=b['search_stages'][0]['chosen_square']:
                raise ValueError('root-only changes source action')
            comparisons.append({'id':requests[i]['id'].rsplit('@',1)[0],'max_label_delta':delta,
                                'root_seconds':a.get('neural_seconds',0)+sum(s['seconds'] for s in a['search_stages']),
                                'recommend_seconds':b.get('neural_seconds',0)+sum(s['seconds'] for s in b['search_stages']),
                                'recommend_action':b['action']})
        report.update(comparisons=comparisons,root_max_seconds=max(c['root_seconds'] for c in comparisons),
                      recommend_max_seconds=max(c['recommend_seconds'] for c in comparisons))
    write_json(root/cfg['output']/('pilot-audit.json' if gpu else 'inspect-audit.json'),report)
    return report
