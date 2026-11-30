"""Versioned root-label/recommendation adapter; fixed model, bounded saved transport."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess
import time

from ..data.development import sha256_file
from ..data.standard_teacher import assets
from ..data.supervision_study import committed_config
from .game import Game
from .rules import Move, Position, play
from .teacher import audit_pv, audit_response, checked_request, checked_sources, native_state, write_json
from .verification import independent_moves, independent_outcome, independent_play


def code_hashes(root):
    paths=[root/'engine/teacher_bridge_v2.cpp',root/'engine/teacher_bridge.cpp',Path(__file__)]
    paths+=sorted((root/'src/jungle_nnue/engine').glob('*.py'))
    return {p.relative_to(root).as_posix():sha256_file(p) for p in paths}


def build(root,protocol):
    cfg=committed_config(root,protocol)
    if platform.system()!='Darwin': raise ValueError('only the offline Mac OpenCL recipe is validated')
    snapshot=checked_sources(root,cfg); manifest,base=assets(root,cfg)
    output=root/cfg['output']; output.mkdir(parents=True); objects=output/'objects'; objects.mkdir()
    cpp=snapshot/'cpp'; compiler=shutil.which('clang++')
    if compiler is None: raise ValueError('clang++ missing')
    selected=re.findall(r'(?m)^  ([a-z0-9_/]+\.cpp)\s*$',(cpp/'CMakeLists.txt').read_text())
    selected=[s for s in selected if s.startswith(('core/','game/','dataio/','neuralnet/','search/'))]
    selected+=['neuralnet/openclbackend.cpp','neuralnet/openclkernels.cpp','neuralnet/openclhelpers.cpp',
               'neuralnet/opencltuner.cpp','program/playutils.cpp']
    selected=list(dict.fromkeys(selected))
    flags=['-std=c++14','-O2','-DUSE_OPENCL_BACKEND','-DNO_GIT_REVISION','-DNO_LIBZIP',
           '-Wno-deprecated-declarations','-I'+str(cpp),'-I'+str(cpp/'external'),
           '-I'+str(cpp/'external/tclap-1.2.2/include'),'-isystem',str(cpp/'external/filesystem-1.5.8/include')]
    jobs=[(cpp/s,objects/(s.replace('/','_')+'.o')) for s in selected]
    jobs.append((root/'engine/teacher_bridge_v2.cpp',objects/'teacher_bridge_v2.o'))
    start=time.perf_counter(); deadline=start+cfg['build_seconds']
    def compile_one(job):
        source,target=job
        with target.with_suffix('.log').open('w') as log:
            subprocess.run([compiler,*flags,'-c',str(source),'-o',str(target)],stdout=log,stderr=log,
                           check=True,timeout=max(.01,deadline-time.perf_counter()))
    with ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(compile_one,jobs))
    binary=output/'teacher-bridge-v2'
    with (output/'link.log').open('w') as log:
        subprocess.run([compiler,*[str(t) for _,t in jobs],'-framework','OpenCL','-lz','-pthread','-o',str(binary)],
                       check=True,stdout=log,stderr=log,timeout=max(.01,deadline-time.perf_counter()))
    result={'binary':binary.relative_to(root).as_posix(),'binary_sha256':sha256_file(binary),
            'seconds':time.perf_counter()-start,'code_sha256':code_hashes(root),
            'protocol_sha256':sha256_file(protocol),'model_assets':manifest,
            'compiler':subprocess.check_output([compiler,'--version'],text=True),
            'translation_units':selected+['engine/teacher_bridge_v2.cpp']}
    write_json(output/'build.json',result); return result


def audit(req,res,gpu=True,independent=False):
    original={k:v for k,v in req.items() if k!='mode'}
    if req.get('mode') not in ('root','recommend') or set(req)!={'id','initial','moves','visits','mode'}:
        raise ValueError('unsupported v2 request')
    if res.get('status')!='ok' or res.get('schema')!='jungle-teacher-v2' or res.get('mode')!=req['mode']:
        raise ValueError('v2 response error/schema/mode')
    result=audit_response(original,res,False); game=checked_request(original); p=game.position
    if independent:
        state=req['initial']
        for move,row in zip(req['moves'],res['replay']):
            if row['selected']!=native_state(Position.from_dict(state),move[0]): raise ValueError('independent selected state differs')
            state=independent_play(state,move)
            if row['completed']!=native_state(Position.from_dict(state)): raise ValueError('independent complete state differs')
        outcome=independent_outcome(state)
        expected=[] if outcome else [list(m) for m in independent_moves(state)]
        if expected!=res['moves'] or res['winner']!=(outcome['winner'] if outcome else None):
            raise ValueError('independent move set/outcome differs')
    if not gpu or res['winner'] is not None:
        if res['search_stages'] or res['chosen_move'] is not None or res['action'] is not None:
            raise ValueError('unexpected search on terminal/inspection')
        return result
    def wld(w):
        if len(w)!=3 or any(not math.isfinite(x) or not 0<=x<=1 for x in w) or abs(sum(w)-1)>1e-6:
            raise ValueError('invalid probability simplex')
    raw=res['neural_system']; wld(raw['white_wld'])
    if raw['side_wld']!=(raw['white_wld'] if p.side==-1 else [raw['white_wld'][1],raw['white_wld'][0],raw['white_wld'][2]]):
        raise ValueError('wrong neural perspective')
    stages=res['search_stages']; action=res['action']; surrender=action['kind']=='surrender'
    if not stages or len(stages)>2 or (req['mode']=='root' and len(stages)!=1): raise ValueError('root/target stages mixed')
    for i,stage in enumerate(stages):
        if stage['stage']!=i or not 1<=stage['values']['visits']<=req['visits']: raise ValueError('stage/visit budget differs')
        wld(stage['values']['white_wld'])
        source=-1 if i==0 else stages[0]['chosen_square']
        for row in stage['analysis']:
            if not row['pv_halfmoves'] or row['pv_halfmoves'][0]!=row['square']: raise ValueError('PV root differs')
            result['pv_halfmoves_audited']+=audit_pv(p,source,row['pv_halfmoves'])
            if independent:
                from ..data.standard_teacher_verification import check_pv
                check_pv(p.to_dict(),source,row['pv_halfmoves'])
    if surrender:
        if action['stage']!=len(stages)-1 or stages[-1]['chosen_square']!=-1 or res['chosen_move'] is not None or res['chosen_state'] is not None:
            raise ValueError('surrender fabricated a board move')
        expected={'kind':'surrender','stage':len(stages)-1}
        if len(stages)==2: expected['source']=stages[0]['chosen_square']
        if action!=expected: raise ValueError('surrender source/stage differs')
        audit_pv(p,-1,[s['chosen_square'] for s in stages])
    elif req['mode']=='root':
        square=stages[0]['chosen_square']
        if type(square) is not int or not 0<=square<63 or action!={'kind':'source','square':square} or p.board[square]*p.side<=0:
            raise ValueError('invalid root source action')
        if res['chosen_move'] is not None or res['chosen_state'] is not None: raise ValueError('root label included target move')
    else:
        m=Move(*res['chosen_move'])
        if len(stages)!=2 or action!={'kind':'move'} or m.to_list()!=[s['chosen_square'] for s in stages] or res['chosen_state']!=native_state(play(p,m)):
            raise ValueError('recommendation is not a complete legal move')
        if independent: independent_play(p.to_dict(),m.to_list())
    return result


def batch(root,cfg,name,requests,seconds,gpu=True):
    manifest,base=assets(root,cfg); built=json.loads((root/cfg['output']/'build.json').read_text())
    if any(sha256_file(root/p)!=h for p,h in built['code_sha256'].items()): raise ValueError('v2 code changed since build')
    binary=root/built['binary']
    if sha256_file(binary)!=built['binary_sha256']: raise ValueError('v2 binary changed')
    folder=root/cfg['output']/name; folder.mkdir()
    if len({r['id'] for r in requests})!=len(requests): raise ValueError('duplicate request IDs')
    for req in requests:
        if req.get('mode') not in ('root','recommend'): raise ValueError('unsupported v2 mode')
        checked_request({k:v for k,v in req.items() if k!='mode'})
    payload=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in requests)
    (folder/'requests.jsonl').write_text(payload)
    command=[str(binary),'--gpu',str(base/'b10c384nbt.bin.gz'),str(base/'opencl-default-fp32.txt'),str(folder/'local-cache')] if gpu else [str(binary),'--inspect']
    start=time.perf_counter(); error=None; code=None
    with (folder/'responses.jsonl').open('w') as out,(folder/'stderr.log').open('w') as err:
        try: code=subprocess.run(command,input=payload,text=True,stdout=out,stderr=err,timeout=seconds).returncode
        except subprocess.TimeoutExpired: error='timeout'
    rows=[]; malformed=None
    for line in (folder/'responses.jsonl').read_text().splitlines():
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: malformed='partial response'; break
    audits=[]; status=Counter()
    if len(rows)>len(requests): raise ValueError('extra native responses')
    for req,res in zip(requests,rows):
        if res['id']!=req['id']: raise ValueError('native response order differs')
        if res.get('status')!='ok': status['native_error']+=1; audits.append({'id':req['id'],'error':res.get('error')}); continue
        try: audits.append(audit(req,res,gpu)); status['ok']+=1
        except (ValueError,KeyError,TypeError,IndexError) as exc: audits.append({'id':req['id'],'error':str(exc)}); status['audit_failed']+=1
    status['not_returned']=len(requests)-len(rows)
    result={'schema':'jungle-teacher-v2-batch','requested':len(requests),'returned':len(rows),
            'status_counts':dict(status),'error':error or malformed,'exit_code':code,
            'elapsed_seconds':time.perf_counter()-start,'audit':audits,'build_sha256':sha256_file(root/cfg['output']/'build.json'),
            'transport_sha256':{n:sha256_file(folder/n) for n in ('requests.jsonl','responses.jsonl','stderr.log')},
            'complete':code==0 and error is None and malformed is None and len(rows)==len(requests) and status['ok']==len(requests)}
    write_json(folder/'result.json',result); return result,rows


def label(res):
    side=res['state']['side']
    if res['winner'] is not None: return [float(res['winner']==side),float(res['winner']==-side),float(res['winner']==0)]
    w=res['search_stages'][0]['values']['white_wld']
    return w if side==-1 else [w[1],w[0],w[2]]
