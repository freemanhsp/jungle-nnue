"""Cost-derived metadata subset, preserving the stopped v1 protocol and evidence."""
from collections import Counter
import json
from pathlib import Path

from .development import sha256_file
from .standard_teacher import checked_package, provenance, request, run_native, summarize_labels, unique_cases
from .standard_teacher_verification import check_response
from .supervision_study import committed_config
from ..engine.teacher import write_json


def select(package,plies):
    return [c for c in unique_cases(package) if c['kind']!='alternative' or c['position']['ply']-1 in plies]


def inputs(root,cfg):
    for item in cfg['inputs'].values():
        if sha256_file(root/item['path'])!=item['sha256']: raise ValueError('subset frozen input changed')
    original=json.loads((root/cfg['inputs']['protocol']['path']).read_text())
    base,package=checked_package(root,original)
    cost=json.loads((base/'cost-decision.json').read_text())
    if cost['proceed']: raise ValueError('subset protocol applies only after original cost stop')
    pilot=json.loads((base/'pilot/result.json').read_text())
    chosen=select(package,cfg['alternative_parent_plies'])
    known={r['request']['id'] for r in pilot['records'] if r['status']=='ok' and r['request']['visits']==64}
    requests=[request(c,64) for c in chosen if request(c,64)['id'] not in known]
    forecast=2*cost['max_64_search_plus_nn_seconds']*len(requests)+original['limits']['max_processes']*cost['overhead_seconds']
    if len(chosen)!=cfg['selected_states'] or len(requests)!=cfg['new_requests'] or forecast>original['limits']['main_seconds']:
        raise ValueError('cost-derived subset inventory/budget changed')
    return original,package,pilot,chosen,requests,forecast


def run(root,protocol):
    cfg=committed_config(root,protocol); original,package,pilot,chosen,requests,forecast=inputs(root,cfg)
    output=root/cfg['output']; output.mkdir(parents=True)
    result=run_native(root,original,output/'main',requests,original['limits']['main_seconds'])
    write_json(output/'execution.json',{**provenance(root,protocol),'subset_code_sha256':sha256_file(Path(__file__)),
              'selected_ids':[c['id'] for c in chosen],'forecast_seconds':forecast,
              'main_result_sha256':sha256_file(output/'main/result.json')})
    combined=sum(p.stat().st_size for p in (root/'artifacts/runs/standard-teacher').rglob('*') if p.is_file())
    if combined>cfg['artifact_bytes_total_v1_v2']: raise ValueError('combined pilot artifacts exceed original cap')
    return {k:result[k] for k in ('status_counts','elapsed_seconds')}


def analyze(root,protocol):
    cfg=committed_config(root,protocol); original,package,pilot,chosen,requests,forecast=inputs(root,cfg)
    output=root/cfg['output']
    main=json.loads((output/'main/result.json').read_text())
    records=pilot['records']+main['records']
    result={**provenance(root,protocol),'subset_code_sha256':sha256_file(Path(__file__)),
            'main_result_sha256':sha256_file(output/'main/result.json'),
            'selected_ids':[c['id'] for c in chosen],'unscored_ids':[c['id'] for c in unique_cases(package) if c not in chosen],
            'coverage':package['coverage'],**summarize_labels(package,records),
            'status_counts':dict(Counter(r['status'] for r in records)),'forecast_seconds':forecast,
            'pilot_seconds':pilot['elapsed_seconds'],'main_seconds':main['elapsed_seconds'],
            'nn_rows':sum(r['response'].get('nn_rows',0) for r in records if r['response'] is not None),
            'search_seconds':sum(s['seconds'] for r in records if r['response'] is not None for s in r['response'].get('search_stages',[])),
            'new_training':False,'old_D_E_opened':False,'split_created':False}
    if (output/'analysis.json').exists(): raise ValueError('preserve previous subset analysis')
    write_json(output/'analysis.json',result); return result


def verify(root,protocol,destination):
    if destination.exists(): raise ValueError('preserve previous subset verification')
    cfg=json.loads(protocol.read_text()); original,package,pilot,chosen,requests,forecast=inputs(root,cfg)
    output=root/cfg['output']; result=json.loads((output/'analysis.json').read_text())
    if result['protocol_sha256']!=sha256_file(protocol) or result['subset_code_sha256']!=sha256_file(Path(__file__)):
        raise ValueError('subset protocol/implementation changed')
    for p,h in result['code_sha256'].items():
        if sha256_file(root/p)!=h: raise ValueError('subset dependency changed')
    if result['main_result_sha256']!=sha256_file(output/'main/result.json') or result['selected_ids']!=[c['id'] for c in chosen]:
        raise ValueError('subset response/inventory changed')
    main=json.loads((output/'main/result.json').read_text())
    if [r['request'] for r in main['records']]!=requests: raise ValueError('main repeated pilot or changed selection')
    for attempt_index,attempt in enumerate(main['attempts']):
        prefix=root/attempt['prefix']
        for suffix,h in attempt['sha256'].items():
            if sha256_file(prefix.with_suffix(suffix))!=h: raise ValueError('subset transport changed')
        raw=[json.loads(s) for s in prefix.with_suffix('.responses.jsonl').read_text().splitlines() if s.strip()]
        saved=[r['response'] for r in main['records'] if r['attempt']==attempt_index and r['response'] is not None]
        if raw!=saved: raise ValueError('saved subset differs from native responses')
    turns=pvs=0; probabilities={}; max_error=0.
    for r in pilot['records']+main['records']:
        if r['status']!='ok': continue
        a,b=check_response(r['request'],r['response']); turns+=a; pvs+=b
        res=r['response']; side=res['state']['side']
        if res['winner'] is not None:
            wld=[float(res['winner']==side),float(res['winner']==-side),float(res['winner']==0)]
        else:
            w,l,d=res['search_stages'][0]['values']['white_wld']; wld=[w,l,d] if side==-1 else [l,w,d]
        probabilities[r['request']['id']]=wld
    for row in result['labels64']:
        max_error=max(max_error,max(abs(a-b) for a,b in zip(row['side_wld'],probabilities[row['id']+'@64'])))
    for row in result['branch_contrasts']:
        a,b=[probabilities[c+'@64'] for c in row['children']]
        utilities=[a[1]-a[0],b[1]-b[0]]
        max_error=max(max_error,abs(abs(utilities[0]-utilities[1])-row['abs_gap']),
                      max(abs(x-y) for x,y in zip(utilities,row['mover_utilities'])))
        children=[next(c for c in package['candidates'] if c['id']==identifier) for identifier in row['children']]
        same_inventory=sorted(x for x in children[0]['position']['board'] if x)==sorted(x for x in children[1]['position']['board'] if x)
        if same_inventory!=row['same_inventory']: raise ValueError('inventory control differs')
    if max_error>1e-12 or result['forecast_seconds']!=forecast: raise ValueError('subset label/cost math differs')
    snapshot=json.loads((root/cfg['inputs']['base_verification']['path']).read_text())
    if snapshot['analysis_sha256']!=cfg['inputs']['base_analysis']['sha256']:
        raise ValueError('original independent verification not bound')
    audit={'schema':'jungle-standard-subset-verification-v1','analysis_sha256':sha256_file(output/'analysis.json'),
           'base_verification_sha256':cfg['inputs']['base_verification']['sha256'],
           'selected_states':len(chosen),'new_teacher_requests':len(requests),'labels64':len(result['labels64']),
           'teacher_history_turns':turns,'pv_halfmoves':pvs,'max_label_math_error':max_error,
           'status_counts':result['status_counts'],'new_training':False,'old_D_E_opened':False,'split_created':False}
    write_json(destination,audit); return audit
