"""Audit saved native outputs, with a second all-target rule replay and no GPU rerun."""
import json
from pathlib import Path
from ..data.development import sha256_file
from .teacher import audit_response, checked_request, checked_sources, write_json
from .verification import independent_moves, independent_outcome, independent_play


def verify(root, folder, output):
    if output.exists(): raise ValueError('preserve previous teacher verification')
    result=json.loads((folder/'result.json').read_text())
    configs=[p for p in (root/'configs/experiments').glob('teacher-*.json')
             if sha256_file(p)==result['protocol_sha256']]
    if len(configs)!=1: raise ValueError('missing unique frozen teacher protocol')
    cfg=json.loads(configs[0].read_text());checked_sources(root,cfg)
    for path,expected in result['code_sha256'].items():
        if sha256_file(root/path)!=expected:raise ValueError('teacher implementation changed')
    for name in ('requests','responses'):
        if sha256_file(folder/(name+'.jsonl'))!=result[name+'_sha256']:
            raise ValueError('saved transport changed')
    requests=[json.loads(x) for x in (folder/'requests.jsonl').read_text().splitlines()]
    responses=[json.loads(x) for x in (folder/'responses.jsonl').read_text().splitlines()]
    frozen=json.loads((root/cfg['inputs']['cases']['path']).read_text())
    expected=[{**r,'visits':result['visits_per_stage']} for r in frozen[:result['requested']]]
    if requests!=expected or len(responses)!=result['returned'] or result['status']!='complete':
        raise ValueError('case inventory/completion differs')
    if 'analysis' in cfg and (result['visits_per_stage']!=cfg['analysis']['visits_per_stage'] or
                              result['requested']!=cfg['analysis']['cases']):
        raise ValueError('analysis budget or case inventory differs')
    assets=result['assets'];build=assets['build']
    if sha256_file(root/build['binary'])!=build['sha256']:raise ValueError('native binary changed')
    base=root/cfg['output']
    if sha256_file(base/'b10c384nbt.bin.gz')!=assets['model_sha256'] or sha256_file(base/'opencl-default-fp32.txt')!=assets['tuner_sha256']:
        raise ValueError('model/tuner changed')
    audited=[]; turns=0
    for req,res in zip(requests,responses):
        audited.append(audit_response(req,res,result['gpu']))
        p=req['initial']
        for m,row in zip(req['moves'],res['replay']):
            p=independent_play(p,m);turns+=1
            if {k:p[k] for k in ('board','side','ply','no_capture')}!={k:row['completed'][k] for k in ('board','side','ply','no_capture')}:
                raise ValueError('second rule replay differs')
        end=independent_outcome(p)
        expected_moves=[] if end is not None else [list(m) for m in sorted(independent_moves(p))]
        if expected_moves!=res['moves'] or res['winner']!=(None if end is None else end['winner']):
            raise ValueError('second all-target rule/outcome differs')
        if result['gpu'] and end is None:independent_play(p,res['chosen_move'])
    if audited!=result['audit']:raise ValueError('saved audit differs')
    verification={'schema':'jungle-teacher-saved-verification-v1','result_sha256':sha256_file(folder/'result.json'),
                  'cases':len(audited),'replayed_complete_turns':turns,
                  'pv_halfmoves':sum(a['pv_halfmoves_audited'] for a in audited),
                  'common_max_error':max(a['common_max_error'] for a in audited),
                  'terminal_cases':sum(a['terminal'] for a in audited),'gpu_rerun':False,'new_training':False,
                  'scope':'fixed assets/transport; original-native vs two Python rule methods; all saved PVs and perspectives'}
    write_json(output,verification);return verification
