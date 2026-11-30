"""Bounded offline native teacher build, complete-state transport, and independent audit."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess
import time
import zipfile

from ..data.development import sha256_file
from ..data.supervision_study import committed_config
from .context import common_globals
from .game import Game, position_hash
from .rules import Move, Position, adjudicate, legal_moves, play


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def checked_request(request):
    if set(request) != {'id', 'initial', 'moves', 'visits'} or not isinstance(request['id'], str):
        raise ValueError('invalid teacher request')
    p = Position.from_dict(request['initial'])
    if p.rules.max_plies != 400 or p.rules.max_no_capture != 200 or p.ply > 400:
        raise ValueError('bridge freezes 400/200 complete-turn rules')
    if type(request['visits']) is not int or not 1 <= request['visits'] <= 64:
        raise ValueError('unsupported visit budget')
    game = Game(p)
    for move in request['moves']:
        if type(move) is not list or len(move) != 2:
            raise ValueError('expected complete moves')
        game.push(Move(*move))
    return game


def native_state(p, source=-1):
    return {'board': list(p.board), 'side': p.side, 'ply': p.ply, 'no_capture': p.no_capture,
            'stage': int(source != -1), 'selected_source': source}


def audit_pv(p, source, halfmoves):
    count = 0
    for index, square in enumerate(halfmoves):
        if type(square) is not int:
            raise ValueError('invalid PV square')
        # Upstream pass is always legal and means immediate surrender, in either stage.
        # It is an extra action of that engine, never a complete board move in ours.
        if square == -1:
            if index != len(halfmoves)-1:
                raise ValueError('PV continues after source-engine surrender')
            return count+1
        outcome = adjudicate(p)
        if outcome is not None:
            raise ValueError('PV continues after terminal')
        moves = legal_moves(p)
        if source == -1:
            if not 0 <= square < 63 or p.board[square]*p.side <= 0:
                raise ValueError('illegal source in PV')
            if square not in {m.source for m in moves} and halfmoves[index+1:] != [-1]:
                raise ValueError('immobile source requires immediate surrender')
            source = square
        else:
            m = Move(source, square)
            if m not in moves:
                raise ValueError('illegal destination in PV')
            p = play(p, m); source = -1
        count += 1
    return count


def audit_response(request, response, gpu=False):
    game = checked_request(request); p = game.position
    if response['id'] != request['id'] or response['state'] != native_state(p):
        raise ValueError('teacher changed restored state')
    expected_replay = [{'selected': native_state(before, m.source), 'completed': native_state(after)}
                       for before, m, after in zip(game.positions, game.moves, game.positions[1:])]
    if response['replay'] != expected_replay or response['history_halfmoves'] != 2*len(game.moves):
        raise ValueError('two-stage transition/history mismatch')
    if response['moves'] != [m.to_list() for m in legal_moves(p)]:
        raise ValueError('full native move set differs')
    outcome = adjudicate(p)
    if response['winner'] != (None if outcome is None else outcome.winner):
        raise ValueError('native outcome differs')
    error = max(abs(a-b) for a,b in zip(response['common_globals'], common_globals(p)))
    if len(response['common_globals']) != 17 or error > 1e-7:
        raise ValueError('native public input differs')
    if (len(response['global64']) != 64 or len(response['spatial48x9x9']) != 48*81 or
            any(not math.isfinite(v) for v in response['global64']+response['spatial48x9x9'])):
        raise ValueError('invalid V201 inputs')
    spatial = response['spatial48x9x9']
    for y in range(9):
        for x in range(9):
            index = y*9+x
            if spatial[index] != int(x < 7): raise ValueError('wrong native board mask')
            piece = p.board[y*7+x]*p.side if x < 7 else 0
            for channel in range(1,17):
                expected = int(piece != 0 and channel == abs(piece)+(8 if piece < 0 else 0))
                if spatial[channel*81+index] != expected:
                    raise ValueError('native piece plane/coordinates differ')
    if any(spatial[22*81:36*81]) or response['global64'][0] != 0:
        raise ValueError('NONE history or stage changed')
    audited = 0
    if gpu and outcome is None:
        raw = response['neural_system']; white = raw['white_wld']; side = raw['side_wld']
        if (len(white) != 3 or any(not math.isfinite(v) or v < 0 or v > 1 for v in white) or
                abs(sum(white)-1) > 1e-6 or side != (white if p.side == -1 else [white[1],white[0],white[2]])):
            raise ValueError('invalid probability/perspective')
        stages = response['search_stages']; m = Move(*response['chosen_move'])
        if (len(stages) != 2 or m not in legal_moves(p) or
                response['chosen_state'] != native_state(play(p,m))):
            raise ValueError('invalid complete chosen move')
        for i,s in enumerate(stages):
            if s['stage'] != i or s['chosen_square'] != m.to_list()[i]:
                raise ValueError('source/target search mixed')
            w = s['values']['white_wld']
            if (len(w) != 3 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in w) or
                    abs(sum(w)-1) > 1e-6 or not 1 <= s['values']['visits'] <= request['visits']):
                raise ValueError('search values or visits outside bound')
            for row in s['analysis']:
                if not row['pv_halfmoves'] or row['pv_halfmoves'][0] != row['square']:
                    raise ValueError('missing root move in PV')
                audited += audit_pv(p, -1 if i == 0 else m.source, row['pv_halfmoves'])
    return {'id': request['id'], 'position_sha256': position_hash(p), 'moves': len(legal_moves(p)),
            'replayed_turns': len(game.moves), 'pv_halfmoves_audited': audited,
            'common_max_error': error, 'terminal': outcome is not None}


def checked_sources(root, config):
    snapshot = root/config['source']['path']
    manifest = snapshot/'.reference-provenance.json'
    if sha256_file(manifest) != config['source']['provenance_sha256']:
        raise ValueError('source provenance changed')
    provenance = json.loads(manifest.read_text())
    if provenance['commit'] != config['source']['revision']:
        raise ValueError('source revision differs')
    for path, expected in provenance['files'].items():
        if path.startswith('cpp/') and sha256_file(snapshot/path) != expected:
            raise ValueError('native source changed: '+path)
    for item in config['inputs'].values():
        if sha256_file(root/item['path']) != item['sha256']:
            raise ValueError('frozen input changed: '+item['path'])
    return snapshot


def build(root, config, output):
    if platform.system() != 'Darwin':
        raise ValueError('current offline recipe requires Apple OpenCL; other builds are unverified')
    snapshot = checked_sources(root, config); cpp = snapshot/'cpp'
    compiler = shutil.which('clang++')
    if compiler is None: raise ValueError('clang++ missing')
    sources = re.findall(r'(?m)^  ([a-z0-9_/]+\.cpp)\s*$', (cpp/'CMakeLists.txt').read_text())
    selected = [s for s in sources if s.startswith(('core/','game/','dataio/','neuralnet/','search/'))]
    selected += ['neuralnet/openclbackend.cpp','neuralnet/openclkernels.cpp',
                 'neuralnet/openclhelpers.cpp','neuralnet/opencltuner.cpp','program/playutils.cpp']
    # Use only translation units in upstream's executable, not abandoned alternate files.
    selected = list(dict.fromkeys(selected))
    objects = output/'objects'; objects.mkdir()
    flags = ['-std=c++14','-O2','-DUSE_OPENCL_BACKEND','-DNO_GIT_REVISION','-DNO_LIBZIP',
             '-Wno-deprecated-declarations','-I'+str(cpp),'-I'+str(cpp/'external'),
             '-I'+str(cpp/'external/tclap-1.2.2/include'),
             '-isystem',str(cpp/'external/filesystem-1.5.8/include')]
    start = time.perf_counter(); deadline = start+config['limits']['build_seconds']
    jobs = [(cpp/s, objects/(s.replace('/','_')+'.o')) for s in selected]
    jobs.append((root/'engine/teacher_bridge.cpp',objects/'teacher_bridge.o'))
    def compile_one(job):
        source, target = job
        with (objects/(target.stem+'.log')).open('w') as log:
            subprocess.run([compiler,*flags,'-c',str(source),'-o',str(target)],
                           stdout=log,stderr=subprocess.STDOUT,check=True,
                           timeout=max(.01,deadline-time.perf_counter()))
        return source.name
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name in pool.map(compile_one,jobs): print('compiled',name,flush=True)
    binary = output/'teacher-bridge'
    with (output/'link.log').open('w') as log:
        subprocess.run([compiler,*[str(t) for _,t in jobs],'-framework','OpenCL','-lz','-pthread',
                        '-o',str(binary)],stdout=log,stderr=subprocess.STDOUT,check=True,
                       timeout=max(.01,deadline-time.perf_counter()))
    result = {'binary':binary.relative_to(root).as_posix(),'sha256':sha256_file(binary),
              'seconds':time.perf_counter()-start,'compiler':subprocess.check_output([compiler,'--version'],text=True),
              'flags':flags,'translation_units':selected+['engine/teacher_bridge.cpp'],
              'bridge_sha256':sha256_file(root/'engine/teacher_bridge.cpp')}
    write_json(output/'build.json',result)
    return result


def prepare(root, protocol):
    config = committed_config(root,protocol); output = root/config['output']; output.mkdir(parents=True)
    built = build(root,config,output)
    asset = config['model']; archive = root/asset['archive']
    if sha256_file(archive) != asset['archive_sha256']: raise ValueError('model archive changed')
    model = output/'b10c384nbt.bin.gz'
    with zipfile.ZipFile(archive) as z:
        member = z.getinfo(asset['member'])
        if member.file_size > 100_000_000: raise ValueError('unexpected weight size')
        with z.open(member) as src, model.open('wb') as dst: shutil.copyfileobj(src,dst)
    tuner = output/'opencl-default-fp32.txt'
    subprocess.run([str(root/built['binary']),'--write-tuner',str(tuner)],check=True,timeout=10)
    result = {'model_sha256':sha256_file(model),'model_bytes':model.stat().st_size,
              'tuner_sha256':sha256_file(tuner),'build':built}
    write_json(output/'assets.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


def run(root, protocol, name, gpu=False, case_limit=None, visits=8):
    config = committed_config(root,protocol); checked_sources(root,config)
    output = root/config['output']; assets = json.loads((output/'assets.json').read_text())
    built = assets['build']; binary = root/built['binary']
    if sha256_file(binary) != built['sha256'] or sha256_file(root/'engine/teacher_bridge.cpp') != built['bridge_sha256']:
        raise ValueError('bridge changed after build')
    cases = json.loads((root/config['inputs']['cases']['path']).read_text())
    requests = [{**c,'visits':visits} for c in cases[:case_limit]]
    for r in requests: checked_request(r)
    folder = output/name; folder.mkdir()
    payload = ''.join(json.dumps(r,separators=(',',':'))+'\n' for r in requests)
    (folder/'requests.jsonl').write_text(payload)
    command = [str(binary),'--inspect']
    if gpu:
        model = output/'b10c384nbt.bin.gz'; tuner = output/'opencl-default-fp32.txt'
        if sha256_file(model) != assets['model_sha256'] or sha256_file(tuner) != assets['tuner_sha256']:
            raise ValueError('model/tuner changed')
        command = [str(binary),'--gpu',str(model),str(tuner),str(output/'local-cache')]
    start = time.perf_counter(); status = 'complete'; error = None
    with (folder/'stderr.log').open('w') as stderr, (folder/'responses.jsonl').open('w') as stdout:
        try:
            subprocess.run(command,input=payload,text=True,stdout=stdout,stderr=stderr,check=True,
                           timeout=config['limits']['gpu_seconds' if gpu else 'inspect_seconds'])
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
            status = 'runtime_failed'; error = str(exc)
    rows = [json.loads(line) for line in (folder/'responses.jsonl').read_text().splitlines() if line.strip()]
    audit = [audit_response(r,s,gpu) for r,s in zip(requests,rows)]
    if len(rows) != len(requests): status = 'incomplete' if status == 'complete' else status
    used = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    if used > config['limits']['artifact_bytes']: raise ValueError('teacher artifacts exceed budget')
    result = {'schema':'jungle-teacher-interface-result-v1','name':name,'gpu':gpu,'status':status,'error':error,
              'date_utc':datetime.now(timezone.utc).isoformat(),'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
              'protocol_sha256':sha256_file(protocol),'visits_per_stage':visits,'requested':len(requests),'returned':len(rows),
              'elapsed_seconds':time.perf_counter()-start,'assets':assets,'audit':audit,
              'responses_sha256':sha256_file(folder/'responses.jsonl'),'requests_sha256':sha256_file(folder/'requests.jsonl'),
              'artifact_bytes':used,'environment':{'system':platform.platform(),'python':platform.python_version()},
              'code_sha256':{p.relative_to(root).as_posix():sha256_file(p) for p in (root/'engine/teacher_bridge.cpp',Path(__file__))}}
    if gpu:
        result['cost']=[{'id':s['id'],'neural_seconds':s.get('neural_seconds'),
                        'stage_search_seconds':[a['seconds'] for a in s.get('search_stages',[])],
                        'nn_rows':s.get('nn_rows')} for s in rows]
    write_json(folder/'result.json',result)
    print(json.dumps({k:result[k] for k in ('name','status','requested','returned','elapsed_seconds','artifact_bytes')},ensure_ascii=False),flush=True)
    return result
