"""Verified completed-TRAIN fixtures for isolated cross-backend development."""
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import uuid
import zipfile

from .development import sha256_file
from .label_production import audit_saved, checked_task, jsonl
from .label_store import canonical_json, request_key

MAX_BYTES = 128 * 1024 * 1024


def safe_name(name):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or '\\' in name or ':' in name or
            any(p in ('', '.', '..') for p in name.split('/')) or str(path) != name):
        raise ValueError('unsafe bundle member: ' + name)
    return path


def import_bundle(archive, destination):
    """Validate before atomically publishing; never overwrite a previous import."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name('.' + destination.name + '-' + uuid.uuid4().hex)
    staging.mkdir()
    try:
        with zipfile.ZipFile(archive) as source:
            members = source.infolist()
            names = [m.filename for m in members]
            if (len(names) != len(set(names)) or len(names) > 128 or
                    sum(m.file_size for m in members) > MAX_BYTES):
                raise ValueError('duplicate members or oversized development bundle')
            for member in members:
                safe_name(member.filename)
                if member.is_dir() or stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError('bundle must contain regular files only')
            if 'manifest.json' not in names or source.getinfo('manifest.json').file_size > 65536:
                raise ValueError('missing/oversized bundle manifest')
            manifest = json.loads(source.read('manifest.json'))
            declared = manifest['files']
            declared_names = [item['path'] for item in declared]
            if (manifest.get('schema') != 'jungle-label-dev-bundle-v1' or
                    len(declared_names) != len(set(declared_names)) or
                    set(names) != set(declared_names) | {'manifest.json'} or
                    'manifest.json' in declared_names):
                raise ValueError('manifest does not bind exactly the bundle payload')
            for item in declared:
                path = safe_name(item['path'])
                member = source.getinfo(str(path))
                if member.file_size != item['bytes']:
                    raise ValueError('bundle file size differs: ' + str(path))
                target = staging / str(path)
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(member) as incoming, target.open('xb') as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
                if sha256_file(target) != item['sha256']:
                    raise ValueError('bundle SHA256 differs: ' + str(path))
            (staging / 'manifest.json').write_bytes(source.read('manifest.json'))
        result = verify_bundle(staging)
        os.rename(staging, destination)
        return {**result, 'destination': str(destination), 'archive_sha256': sha256_file(archive)}
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def verify_bundle(folder):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    if manifest.get('schema') != 'jungle-label-dev-bundle-v1':
        raise ValueError('not a label development bundle')
    names = [item['path'] for item in manifest['files']]
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
    if (len(names) != len(set(names)) or 'manifest.json' in names or
            set(names) | {'manifest.json'} != actual):
        raise ValueError('imported manifest does not bind exactly the directory payload')
    for item in manifest['files']:
        path = folder / str(safe_name(item['path']))
        if (not path.resolve().is_relative_to(folder.resolve()) or path.is_symlink() or
                path.stat().st_size != item['bytes'] or sha256_file(path) != item['sha256']):
            raise ValueError('imported bundle file changed: ' + item['path'])
    tasks = list(jsonl(folder / 'fixtures/tasks.jsonl'))
    requests = list(jsonl(folder / 'fixtures/mac-transport-requests.jsonl'))
    responses = list(jsonl(folder / 'fixtures/mac-transport-responses.jsonl'))
    baselines = list(jsonl(folder / 'fixtures/mac-baseline-labels.jsonl'))
    if not 0 < manifest['rows'] <= 64 or {len(tasks), len(requests), len(responses), len(baselines)} != {manifest['rows']}:
        raise ValueError('completed fixture row counts differ')
    teacher = json.loads((folder / 'teacher/mac-teacher-spec.json').read_text())
    mac_assets = json.loads((folder / 'teacher/mac-assets.json').read_text())
    if (teacher['model_sha256'] != manifest['teacher_model_sha256'] or
            teacher['model_sha256'] != sha256_file(folder / 'teacher/b10c384nbt.bin.gz') or
            teacher['build_sha256'] != sha256_file(folder / 'teacher/mac-build.json') or
            teacher['tuner_sha256'] != sha256_file(folder / 'teacher/mac-opencl-default-fp32.txt') or
            teacher['model_sha256'] != mac_assets['model_sha256']):
        raise ValueError('Mac baseline teacher identity differs')
    if len({t['request']['id'] for t in tasks}) != len(tasks) or len({r['id'] for r in requests}) != len(requests):
        raise ValueError('duplicate candidate or transport identities')
    audited_pv = 0
    for task, request, response, baseline in zip(tasks, requests, responses, baselines):
        checked_task(task)
        if (task['request']['mode'] != 'root' or task['request']['visits'] != 64 or
                canonical_json({k: v for k, v in task['request'].items() if k != 'id'}) !=
                canonical_json({k: v for k, v in request.items() if k != 'id'}) or
                baseline['candidate_id'] != task['provenance']['candidate_id'] or
                baseline['group_id'] != task['group_id'] or baseline['teacher_spec'] != teacher or
                baseline['transport_id'] != request['id'] or response['id'] != request['id'] or
                baseline['completion_origin'] != 'frozen-native-teacher' or
                request_key(task['request'], teacher) != baseline['mac_request_key']):
            raise ValueError('Mac request/response/task correspondence differs')
        target, evidence = audit_saved(request, response)
        if target != baseline['target_wld']:
            raise ValueError('saved Mac root WLD differs from audited response')
        audited_pv += evidence['native']['pv_halfmoves_audited']
    return {'schema': 'jungle-label-dev-bundle-verification-v1', 'passed': True,
            'rows': len(tasks), 'mac_pv_halfmoves_audited': audited_pv,
            'manifest_sha256': sha256_file(folder / 'manifest.json'),
            'model_sha256': teacher['model_sha256'],
            'development_only': True, 'new_production_labels': 0, 'teacher_calls': 0}
