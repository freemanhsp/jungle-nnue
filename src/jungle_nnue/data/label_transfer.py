"""Bounded import of producer-verified complete TRAIN request transfers."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import uuid
import zipfile

from .development import sha256_file
from .katago_v201 import board_family
from .label_dev_bundle import safe_name
from .label_production import checked_task, jsonl
from .label_store import canonical_json
from ..engine.rules import adjudicate
from ..engine.verification import independent_outcome

SCHEMA = 'jungle-label-request-transfer-bundle-v1'
POLICY = 'standard-board-restart-400-200-v1'
PAYLOAD = {'tasks.jsonl', 'source-seal.json', 'mac-teacher-spec.json', 'README.md'}


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def checked_payload(folder):
    folder = Path(folder).resolve()
    manifest = json.loads((folder / 'manifest.json').read_text())
    if (manifest.get('schema') != SCHEMA or manifest.get('role') != 'train' or
            manifest.get('label_status') != 'unlabeled' or manifest.get('mode') != 'root' or
            manifest.get('visits') != 64 or manifest.get('restart_policy') != POLICY or
            type(manifest.get('rows')) is not int or not 1 <= manifest['rows'] <= 100000 or
            manifest.get('all_registry_preparation_proofs_verified') is not True or
            any(manifest.get(k) != 0 for k in ('candidate_overlap_with_mac_batch',
                'state_overlap_with_mac_batch', 'request_overlap_with_mac_jobs'))):
        raise ValueError('unsupported or conflicting TRAIN transfer manifest')
    names = [item['path'] for item in manifest['files']]
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
    if len(names) != len(set(names)) or set(names) != PAYLOAD or actual != PAYLOAD | {'manifest.json'}:
        raise ValueError('transfer manifest must bind exactly the expected files')
    for item in manifest['files']:
        path = folder / str(safe_name(item['path']))
        if (path.is_symlink() or not path.resolve().is_relative_to(folder) or
                path.stat().st_size != item['bytes'] or sha256_file(path) != item['sha256']):
            raise ValueError('transfer payload changed: ' + item['path'])
    seal = json.loads((folder / 'source-seal.json').read_text())
    if (seal.get('schema') != 'jungle-npz-recovery-seal-v1' or seal.get('policy') != POLICY or
            digest({k:v for k,v in seal.items() if k != 'sha256'}) != seal['sha256'] or
            seal['sha256'] != manifest['seal_sha256'] or
            seal['protection_sha256'] != manifest['protection_sha256'] or
            seal['archive']['prior_verified_sha256'] != manifest['archive_sha256']):
        raise ValueError('source seal identity differs from transfer manifest')
    teacher = json.loads((folder / 'mac-teacher-spec.json').read_text())
    if teacher.get('target') != 'source-root-search-wld-stm' or teacher.get('rules') != 'scoring0-DRAW-NONE-400-200':
        raise ValueError('transfer requests another teacher target/rules')
    return manifest, seal, teacher


def checked_transfer_task(task, manifest, seal):
    if set(task) != {'schema','role','group_id','request','position','position_sha256','provenance'}:
        raise ValueError('unexpected complete transfer task fields')
    p = checked_task(task)
    proof, request = task['provenance'], task['request']
    if (p.side != 1 or p.ply != 0 or p.no_capture != 0 or request['moves'] != [] or
            request['mode'] != 'root' or request['visits'] != 64 or
            adjudicate(p) is not None or independent_outcome(p.to_dict()) is not None):
        raise ValueError('transfer requires nonterminal root64 restart states')
    encoded = bytes(v + 8 for v in p.board)
    state = hashlib.sha256(encoded).hexdigest()
    index = proof['row_zero_based']
    sha = proof['npz_sha256']
    candidate = 'npz:' + sha + ':' + str(index)
    prefix = 'npz-component:' + seal['sha256'] + ':'
    group = task['group_id']
    stage = proof['source_stage']
    chosen = proof['source_chosen_square']
    if (proof.get('source') != 'katago-animalchess-npz-restart' or
            proof.get('original_role') != 'train' or proof.get('restart_policy') != POLICY or
            proof.get('seal_sha256') != manifest['seal_sha256'] or
            proof.get('protection_sha256') != manifest['protection_sha256'] or
            proof.get('archive_sha256') != manifest['archive_sha256'] or
            proof.get('source_revision') != seal['archive']['source_revision'] or
            proof.get('registry_state_key') != state or
            proof.get('family') != board_family(p.board, 0, 'draw', 'none') or
            type(index) is not int or not 0 <= index < 50000 or not re.fullmatch('[0-9a-f]{64}', sha) or
            request['id'] != candidate or proof.get('candidate_id') != candidate or
            not group.startswith(prefix) or not re.fullmatch('[0-9a-f]{32}', group[len(prefix):]) or
            not re.fullmatch('katago-animalchess:game:[0-9a-f]{32}', proof['source_game_id']) or
            proof.get('original_history_available') is not False or
            proof.get('history_origin') != 'explicit-new-initial-board' or
            any(proof.get(k) is not None for k in ('original_ply', 'original_no_capture', 'original_side_absolute')) or
            proof.get('source_labels_reused') is not False or type(stage) is not int or stage not in (0, 1) or
            proof.get('stage1_selection_removed') is not bool(stage) or
            (stage == 0 and chosen is not None) or
            (stage == 1 and (type(chosen) is not int or not 0 <= chosen < 63 or p.board[chosen] <= 0))):
        raise ValueError('restart request/provenance differs from producer seal')
    return state


def verify_transfer(folder):
    manifest, seal, _ = checked_payload(folder)
    games, groups, members, stages, candidates = {}, Counter(), set(), Counter(), set()
    previous = manifest['after_state_key']
    first, count = None, 0
    for task in jsonl(Path(folder) / 'tasks.jsonl'):
        key = checked_transfer_task(task, manifest, seal)
        if key <= previous or task['request']['id'] in candidates:
            raise ValueError('duplicate or out-of-order transfer task')
        previous = key
        first = key if first is None else first
        proof, group = task['provenance'], task['group_id']
        game = proof['source_game_id']
        if game in games and games[game] != group:
            raise ValueError('source game crosses frozen components')
        games[game] = group
        groups[group] += 1
        members.add(proof['archive_member'])
        stages[str(proof['source_stage'])] += 1
        candidates.add(task['request']['id'])
        count += 1
        if count > manifest['rows']:
            raise ValueError('too many transfer rows')
        if count % 10000 == 0:
            print('verified transfer rows:', count, flush=True)
    actual = {'rows': count, 'source_games': len(games), 'components': len(groups),
        'source_members': len(members), 'maximum_rows_per_component': max(groups.values(), default=0),
        'source_stage_counts': dict(stages), 'first_state_key': first, 'last_state_key': previous}
    if any(manifest[k] != v for k,v in actual.items()):
        raise ValueError('transfer scope/counts differ from manifest')
    return {'schema': 'jungle-label-transfer-verification-v1', 'passed': True, **actual,
        'manifest_sha256': sha256_file(Path(folder) / 'manifest.json'),
        'seal_sha256': seal['sha256'], 'tasks_sha256': sha256_file(Path(folder) / 'tasks.jsonl'),
        'source_authority': 'producer-verified registry proofs; local payload and complete-state verification',
        'teacher_calls': 0}


def import_transfer(archive, destination, expected_sha256=None):
    archive, destination = Path(archive), Path(destination)
    archive_sha = sha256_file(archive)
    if expected_sha256 is not None and archive_sha != expected_sha256:
        raise ValueError('transfer archive SHA256 mismatch')
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name('.' + destination.name + '-' + uuid.uuid4().hex)
    temporary.mkdir()
    try:
        with zipfile.ZipFile(archive) as source:
            members = source.infolist()
            if (len(members) != 5 or {m.filename for m in members} != PAYLOAD | {'manifest.json'} or
                    sum(m.file_size for m in members) > 1024**3):
                raise ValueError('unexpected or oversized transfer ZIP')
            for member in members:
                safe_name(member.filename)
                if member.is_dir() or stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError('transfer members must be regular files')
                if member.filename != 'tasks.jsonl' and member.file_size > 65536:
                    raise ValueError('oversized transfer metadata')
                with source.open(member) as incoming, (temporary / member.filename).open('xb') as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
        result = verify_transfer(temporary)
        os.rename(temporary, destination)
        return {**result, 'archive_sha256': archive_sha, 'destination': str(destination)}
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
