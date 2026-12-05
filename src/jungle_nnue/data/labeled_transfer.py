"""Source-preserving import of TRAIN labels returned by a second computer.

This validates transport, state and provenance, not missing native responses or
backend numerical equivalence. No teacher or protected confirmation is opened.
"""

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import time
import zipfile

from .development import sha256_file
from .label_production import TASK_SCHEMA, checked_task
from .label_store import canonical_json, request_key
from .research import row_family
from .supervision_study import committed_config, provenance
from ..engine.context import observation
from ..engine.game import position_hash
from ..engine.rules import Position, adjudicate
from ..engine.verification import independent_outcome

SCHEMA = 'jungle-labeled-transfer-import-v1'
MAX_ARCHIVE_BYTES = 700_000_000
MAX_LINE_BYTES = 1_000_000
SEMANTIC_TEACHER_FIELDS = ('schema', 'target', 'order', 'rules', 'source_revision',
                           'model_sha256', 'pv_auditor_sha256')
RESTART_POLICY = 'standard-board-restart-400-200-v1'


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON field: ' + key)
        result[key] = value
    return result


def _json(payload):
    def nonfinite(value):
        raise ValueError('nonfinite JSON number: ' + value)
    return json.loads(payload, object_pairs_hook=_pairs, parse_constant=nonfinite)


def _digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _path(root, relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError('paths must be project-relative')
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError('path escapes project root')
    return resolved


def _binding(root, item):
    path = _path(root, item['path'])
    if path.stat().st_size != item['bytes'] or sha256_file(path) != item['sha256']:
        raise ValueError('bound input changed: ' + item['path'])
    return path


def _lines(stream):
    while True:
        raw = stream.readline(MAX_LINE_BYTES + 1)
        if not raw:
            return
        if len(raw) > MAX_LINE_BYTES or not raw.strip():
            raise ValueError('oversized or empty JSONL record')
        value = _json(raw)
        if not isinstance(value, dict):
            raise ValueError('JSONL record must be an object')
        yield raw, value


def _simplex(value):
    if (not isinstance(value, list) or len(value) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in value)
            or abs(sum(value) - 1) > 1e-6):
        raise ValueError('target must be a finite W/L/D probability simplex')


def _identity(row):
    for name in ('id', 'group_id', 'episode_id'):
        if not isinstance(row.get(name), str) or not row[name]:
            raise ValueError('missing row identity: ' + name)


def _row_state(row, role, *, unit_weight=False):
    _identity(row)
    p = Position.from_dict(row['position'])
    if (row.get('dataset_schema') != 'jungle-standard-teacher-row-v1'
            or row.get('split') != role or p.rules.max_plies != 400 or p.rules.max_no_capture != 200
            or any(row.get(k) != v for k, v in observation(p, check_terminal=False).items())):
        raise ValueError('row observation, role or standard rules differ')
    _simplex(row['target_wld'])
    weight = row.get('weight')
    if (type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0
            or unit_weight and weight != 1):
        raise ValueError('invalid row weight')
    if adjudicate(p) is not None or independent_outcome(p.to_dict()) is not None:
        raise ValueError('TRAIN/dev material must be independently nonterminal')
    if 'position_sha256' in row and row['position_sha256'] != position_hash(p):
        raise ValueError('row position hash differs')
    return p


def _reference_index(path, item, role):
    result = {k: set() for k in ('id', 'group_id', 'episode_id', 'family', 'position_sha256', 'state_key')}
    count = 0
    with path.open('rb') as stream:
        for _, row in _lines(stream):
            p = _row_state(row, role)
            if row['id'] in result['id']:
                raise ValueError('duplicate reference candidate')
            for key in ('id', 'group_id', 'episode_id'):
                result[key].add(row[key])
            result['family'].add(row_family(row))
            result['position_sha256'].add(position_hash(p))
            state_key = row.get('provenance', {}).get('registry_state_key')
            if state_key:
                result['state_key'].add(state_key)
            count += 1
    if count != item['rows']:
        raise ValueError('reference row count differs')
    result['rows'] = count
    return result


def _source_metadata(cfg, paths):
    manifest = _json(paths['source_manifest'].read_bytes())
    plan_key = 'source_prepare_plan' if 'source_prepare_plan' in paths else 'source_plan'
    plan = _json(paths[plan_key].read_bytes())
    if (manifest.get('schema') != 'jungle-label-request-transfer-bundle-v1'
            or manifest.get('rows') != cfg['expected_rows'] or manifest.get('role') != 'train'
            or manifest.get('seal_sha256') != cfg['seal_sha256']
            or manifest.get('protection_sha256') != cfg['protection_sha256']
            or manifest.get('restart_policy') != RESTART_POLICY
            or manifest.get('mode') != 'root' or manifest.get('visits') != 64
            or plan.get('schema') != 'jungle-label-request-transfer-plan-v1'
            or plan.get('target_rows') != cfg['expected_rows']):
        raise ValueError('original transfer manifest/prepare plan differs')
    files = {f['path']: f for f in manifest['files']}
    if len(files) != len(manifest['files']):
        raise ValueError('duplicate original manifest file')
    for input_name, filename in [('tasks', 'tasks.jsonl'), ('mac_teacher_spec', 'mac-teacher-spec.json')]:
        expected = files.get(filename, {})
        item = cfg['inputs'][input_name]
        if expected.get('sha256') != item['sha256'] or expected.get('bytes') != item['bytes']:
            raise ValueError('original manifest input binding differs: ' + input_name)
    return manifest


def _archive(zip_path):
    archive = zipfile.ZipFile(zip_path)
    try:
        infos = archive.infolist()
        names = set()
        for info in infos:
            name = info.filename
            parts = name.rstrip('/').split('/')
            if (name in names or not name or info.orig_filename != name
                    or chr(92) in name or ':' in name or chr(0) in name
                    or name.startswith('/') or any(p in ('', '.', '..') for p in parts)
                    or stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 1):
                raise ValueError('unsafe, duplicate, symlink or encrypted ZIP member')
            names.add(name)
        if sum(info.file_size for info in infos) > MAX_ARCHIVE_BYTES:
            raise ValueError('ZIP expanded-byte limit exceeded')
        manifests = [i for i in infos if not i.is_dir() and PurePosixPath(i.filename).name == 'manifest.json']
        if len(manifests) != 1 or manifests[0].file_size > 2_000_000:
            raise ValueError('ZIP requires exactly one bounded manifest')
        manifest_info = manifests[0]
        manifest = _json(archive.read(manifest_info))  # Full read validates its CRC.
        prefix = str(PurePosixPath(manifest_info.filename).parent)
        prefix = '' if prefix == '.' else prefix + '/'
        files = manifest.get('files', [])
        expected = {manifest_info.filename}
        members = []
        for item in files:
            filename = item.get('file')
            if (not isinstance(filename, str) or PurePosixPath(filename).name != filename
                    or not filename.endswith('.jsonl') or type(item.get('rows')) is not int or item['rows'] <= 0):
                raise ValueError('invalid listed ZIP data member')
            name = prefix + filename
            if name in expected or name not in names:
                raise ValueError('duplicate/missing listed ZIP member')
            expected.add(name)
            members.append((archive.getinfo(name), item))
        if not members or {i.filename for i in infos if not i.is_dir()} != expected:
            raise ValueError('ZIP contains unlisted files or no labels')
        allowed_dirs = {str(parent) + '/' for name in expected for parent in PurePosixPath(name).parents if str(parent) != '.'}
        if any(i.is_dir() and (i.filename not in allowed_dirs or i.file_size) for i in infos):
            raise ValueError('ZIP contains unrelated directory')
        return archive, manifest, members, manifest_info
    except BaseException:
        archive.close()
        raise


class _Summary:
    def __init__(self):
        self.rows = 0
        self.groups = Counter()
        self.games = set()
        self.stages = Counter()
        self.pieces = Counter()
        self.modal = Counter()
        self.target = [0., 0., 0.]
        self.group_targets = {}
        self.unknown = Counter()
        self.zero = Counter()

    def add(self, row):
        self.rows += 1
        self.groups[row['group_id']] += 1
        group_target = self.group_targets.setdefault(row['group_id'], [0., 0., 0.])
        self.games.add(row['episode_id'])
        proof = row['provenance']
        self.stages[str(proof.get('source_stage'))] += 1
        self.pieces[str(sum(bool(v) for v in row['board']))] += 1
        self.modal['WLD'[max(range(3), key=row['target_wld'].__getitem__)]] += 1
        for i, value in enumerate(row['target_wld']):
            self.target[i] += value
            group_target[i] += value
        for name in ('original_ply', 'original_no_capture', 'original_side_absolute'):
            self.unknown[name] += proof.get(name) is None
        self.unknown['original_history_unavailable'] += proof.get('original_history_available') is False
        for name in ('ply', 'no_capture'):
            self.zero[name] += row['position'][name] == 0

    def result(self):
        return {'rows': self.rows, 'components': len(self.groups), 'source_games': len(self.games),
                'maximum_rows_per_component': max(self.groups.values(), default=0),
                'source_stage_counts': dict(self.stages), 'piece_counts': dict(sorted(self.pieces.items())),
                'target_wld_row_mean': [x / self.rows for x in self.target] if self.rows else [0., 0., 0.],
                'target_wld_component_mean': [sum(values[i] / self.groups[group]
                    for group, values in self.group_targets.items()) / len(self.groups)
                    for i in range(3)] if self.groups else [0., 0., 0.],
                'modal_classes': dict(self.modal), 'history_unknown': dict(self.unknown),
                'zero_restart_counters': dict(self.zero)}


def _task_index(path, cfg):
    tasks = {}
    positions = set()
    states = set()
    with path.open('rb') as stream:
        for ordinal, (_, task) in enumerate(_lines(stream)):
            p = checked_task(task)
            proof = task['provenance']
            if (task['schema'] != TASK_SCHEMA or task['request']['id'] != proof['candidate_id']
                    or task['request']['mode'] != 'root' or task['request']['visits'] != 64
                    or task['request']['initial'] != p.to_dict() or task['request']['moves']
                    or p.side != 1 or p.ply != 0 or p.no_capture != 0
                    or p.rules.max_plies != 400 or p.rules.max_no_capture != 200
                    or proof.get('seal_sha256') != cfg['seal_sha256']
                    or proof.get('protection_sha256') != cfg['protection_sha256']
                    or proof.get('restart_policy') != RESTART_POLICY
                    or proof.get('source_labels_reused') is not False
                    or proof.get('original_history_available') is not False
                    or proof.get('history_origin') != 'explicit-new-initial-board'
                    or any(proof.get(k) is not None for k in ('original_ply', 'original_no_capture', 'original_side_absolute'))
                    or type(proof.get('source_stage')) is not int or proof['source_stage'] not in (0, 1)
                    or proof.get('stage1_selection_removed') is not bool(proof['source_stage'])
                    or adjudicate(p) is not None or independent_outcome(p.to_dict()) is not None):
                raise ValueError('original task restart/seal contract differs')
            for field in ('source', 'source_game_id', 'candidate_id', 'registry_state_key', 'family'):
                if not isinstance(proof.get(field), str) or not proof[field]:
                    raise ValueError('missing original provenance field: ' + field)
            if proof['family'] != row_family(observation(p, check_terminal=False)):
                raise ValueError('original task board/mirror family differs')
            if proof['registry_state_key'] != hashlib.sha256(bytes(v + 8 for v in p.board)).hexdigest():
                raise ValueError('original registry state key differs from board')
            candidate = proof['candidate_id']
            if candidate in tasks or task['position_sha256'] in positions or proof['registry_state_key'] in states:
                raise ValueError('duplicate original canonical task/state')
            positions.add(task['position_sha256'])
            states.add(proof['registry_state_key'])
            tasks[candidate] = (ordinal, _digest(task))
    if len(tasks) != cfg['expected_rows']:
        raise ValueError('original task count differs')
    return tasks


def _exported_task(row):
    proof = dict(row['provenance'])
    if proof.pop('position', None) != row['position'] or proof.pop('position_sha256', None) != row['position_sha256']:
        raise ValueError('exported provenance state/hash differs')
    return {'schema': TASK_SCHEMA, 'role': 'train', 'group_id': row['group_id'],
            'request': row['request'], 'position': row['position'],
            'position_sha256': row['position_sha256'], 'provenance': proof}


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _output_binding(path, root, output, rows=None):
    item = {'path': (output.relative_to(root) / path.name).as_posix(),
            'sha256': sha256_file(path), 'bytes': path.stat().st_size}
    if rows is not None:
        item['rows'] = rows
    return item


def run(root, protocol):
    root = Path(root).resolve()
    protocol = Path(protocol)
    if not protocol.is_absolute():
        protocol = _path(root, protocol)
    cfg = committed_config(root, protocol)
    if (cfg.get('schema') != SCHEMA or type(cfg.get('expected_rows')) is not int or cfg['expected_rows'] <= 0
            or type(cfg.get('subset_rows')) is not int or not 0 < cfg['subset_rows'] <= cfg['expected_rows']
            or not isinstance(cfg.get('subset_salt'), str) or not cfg['subset_salt']):
        raise ValueError('unsupported labeled-transfer protocol')
    needed = {'exports_zip', 'tasks', 'source_manifest', 'mac_teacher_spec', 'natural', 'dev', 'r10000'}
    if (not needed <= cfg['inputs'].keys()
            or not {'source_prepare_plan', 'source_plan'} & cfg['inputs'].keys()
            or cfg['inputs'].keys() - (needed | {'source_prepare_plan', 'source_plan'})):
        raise ValueError('missing frozen import input')
    output = _path(root, cfg['output'])
    if output.exists():
        raise FileExistsError('complete import output already exists')
    started = time.perf_counter()
    paths = {name: _binding(root, item) for name, item in cfg['inputs'].items()}
    source = _source_metadata(cfg, paths)
    mac_spec = _json(paths['mac_teacher_spec'].read_bytes())
    refs = {name: _reference_index(paths[name], cfg['inputs'][name], 'dev' if name == 'dev' else 'train')
            for name in ('natural', 'dev', 'r10000')}
    tasks = _task_index(paths['tasks'], cfg)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.' + output.name + '-', dir=output.parent))
    try:
        archive, remote, members, manifest_info = _archive(paths['exports_zip'])
        with archive:
            binding = remote.get('binding', {})
            expected_plan = cfg.get('remote_plan_sha256')
            if expected_plan is None:
                expected_plan = cfg['inputs']['source_plan']['sha256']
            if (remote.get('schema') != 'jungle-labeled-transfer-export-v1'
                    or remote.get('complete') is not True or remote.get('rows') != cfg['expected_rows']
                    or remote.get('expected_rows') != cfg['expected_rows']
                    or binding.get('schema') != 'jungle-label-transfer-binding-v1'
                    or binding.get('manifest_sha256') != cfg['inputs']['source_manifest']['sha256']
                    or binding.get('tasks_sha256') != cfg['inputs']['tasks']['sha256']
                    or binding.get('seal_sha256') != cfg['seal_sha256']
                    or binding.get('plan_sha256') != expected_plan or binding.get('rows') != cfg['expected_rows']):
                raise ValueError('remote export binding differs')
            spec = binding['teacher_spec']
            for field in SEMANTIC_TEACHER_FIELDS:
                if field not in spec or field not in mac_spec or spec[field] != mac_spec[field]:
                    raise ValueError('semantic teacher specification differs: ' + field)
            if spec.get('backend') != 'cuda' or spec.get('order') != ['W', 'L', 'D']:
                raise ValueError('expected unchanged CUDA/WLD teacher binding')
            selected = {candidate for candidate, _ in sorted(tasks.items(),
                key=lambda item: hashlib.sha256((cfg['subset_salt'] + ':' + item[0]).encode()).digest())[:cfg['subset_rows']]}
            positions, states, keys = set(), set(), set()
            offsets = {}
            ordinal_base = None
            full_summary, small_summary = _Summary(), _Summary()
            group_overlap, game_overlap = set(), set()
            verified_files = []
            with (temporary / 'rows.spool').open('w+b') as spool:
                for info, item in members:
                    digest = hashlib.sha256()
                    count = 0
                    with archive.open(info) as stream:
                        for raw, row in _lines(stream):
                            digest.update(raw)
                            p = _row_state(row, 'train', unit_weight=True)
                            original = tasks.get(row['id'])
                            if original is None or _digest(_exported_task(row)) != original[1]:
                                raise ValueError('export row differs from exact original task/source')
                            ordinal = row.get('transfer_ordinal')
                            if type(ordinal) is not int:
                                raise ValueError('invalid transfer ordinal')
                            base = ordinal - original[0]
                            if base not in (0, 1) or ordinal_base is not None and base != ordinal_base:
                                raise ValueError('transfer ordinal differs from original task order')
                            ordinal_base = base
                            proof = row['provenance']
                            if (row.get('transfer_manifest_sha256') != cfg['inputs']['source_manifest']['sha256']
                                    or row['teacher_spec'] != spec or request_key(row['request'], spec) != row['request_key']
                                    or row['episode_id'] != proof['source_game_id']
                                    or row['sample_kind'] != proof.get('sample_kind', 'anchor')
                                    or row.get('parent_id') != proof.get('parent_id') or row.get('move') != proof.get('move')
                                    or row['teacher'].get('target') != 'frozen-native-teacher'
                                    or row['teacher'].get('visits') != row['request']['visits']
                                    or not isinstance(row['teacher'].get('response_id'), str) or not row['teacher']['response_id']):
                                raise ValueError('exported specification/request/label identity differs')
                            # Revalidate row history with both implementations, independently of its task digest.
                            checked_task(_exported_task(row))
                            family = row_family(row)
                            for name in ('natural', 'dev'):
                                ref = refs[name]
                                if (family in ref['family'] or any(row[f] in ref[f] for f in ('id', 'group_id', 'episode_id'))):
                                    raise ValueError('cross-role/domain board or identity overlap: ' + name)
                            old = refs['r10000']
                            state_key = proof['registry_state_key']
                            phash = position_hash(p)
                            if row['id'] in old['id'] or phash in old['position_sha256'] or state_key in old['state_key']:
                                raise ValueError('new/old restart candidate or state overlap')
                            if (row['id'] in offsets or phash in positions or state_key in states or row['request_key'] in keys):
                                raise ValueError('duplicate/conflicting exported task or canonical state')
                            positions.add(phash); states.add(state_key); keys.add(row['request_key'])
                            if row['group_id'] in old['group_id']:
                                group_overlap.add(row['group_id'])
                            if row['episode_id'] in old['episode_id']:
                                game_overlap.add(row['episode_id'])
                            payload = raw if raw.endswith(b'\n') else raw + b'\n'
                            offsets[row['id']] = (original[0], spool.tell(), len(payload))
                            spool.write(payload)
                            full_summary.add(row)
                            if row['id'] in selected:
                                small_summary.add(row)
                            count += 1
                    if count != item['rows'] or digest.hexdigest() != item['sha256']:
                        raise ValueError('ZIP member count/SHA256 differs: ' + info.filename)
                    if 'bytes' in item and item['bytes'] != info.file_size:
                        raise ValueError('ZIP member byte count differs')
                    verified_files.append({'member': info.filename, 'sha256': digest.hexdigest(),
                                           'bytes': info.file_size, 'rows': count, 'crc_verified': True})
                if len(offsets) != cfg['expected_rows'] or offsets.keys() != tasks.keys():
                    raise ValueError('export does not contain every unique original task')
                full_name = 'c' + str(cfg['expected_rows']) + '.jsonl'
                small_name = 'c' + str(cfg['subset_rows']) + '.jsonl'
                if full_name == small_name:
                    raise ValueError('nested subset must be smaller than full export')
                with (temporary / full_name).open('xb') as full, (temporary / small_name).open('xb') as small:
                    for candidate, (_, offset, length) in sorted(offsets.items(), key=lambda item: item[1][0]):
                        spool.seek(offset)
                        raw = spool.read(length)
                        if len(raw) != length:
                            raise ValueError('incomplete import spool')
                        full.write(raw)
                        if candidate in selected:
                            small.write(raw)
                    full.flush(); os.fsync(full.fileno()); small.flush(); os.fsync(small.fileno())
            (temporary / 'rows.spool').unlink()
            domains = {'c' + str(cfg['expected_rows']): full_summary.result(),
                       'c' + str(cfg['subset_rows']): small_summary.result()}
            for key in ('source_games', 'components', 'maximum_rows_per_component', 'source_stage_counts'):
                if key in source and source[key] != full_summary.result()[key]:
                    raise ValueError('export provenance summary differs from original manifest: ' + key)
            audit = {**provenance(root, protocol), 'schema': 'jungle-labeled-transfer-data-audit-v1',
                'passed': True, 'ready_for_exploratory_training': True,
                'readiness': 'structural/provenance exploratory support; native teacher certification incomplete',
                'raw_responses_available': False, 'native_labels_independently_reaudited': False,
                'remote_plan_available': False, 'remote_plan_sha256': expected_plan,
                'backend_numerical_equivalence_verified': False, 'teacher_semantic_fields_equal': list(SEMANTIC_TEACHER_FIELDS),
                'teacher_backend_identity_preserved': True, 'all_original_tasks_matched': True,
                'nested_labels_identical': True, 'transfer_ordinal_base': ordinal_base,
                'cross_role_overlap': 0, 'old_restart_candidate_state_overlap': 0,
                'old_restart_group_overlap_allowed_train_only': len(group_overlap),
                'old_restart_source_game_overlap_allowed_train_only': len(game_overlap),
                'source_archive_rescanned': False, 'teacher_calls': 0, 'training_performed': False,
                'confirmation_opened': False, 'domains': domains, 'verified_zip_files': verified_files,
                'zip_manifest': {'member': manifest_info.filename, 'sha256': hashlib.sha256(archive.read(manifest_info)).hexdigest()},
                'elapsed_seconds': time.perf_counter() - started}
            _write_json(temporary / 'teacher-spec.json', spec)
            _write_json(temporary / 'data-audit.json', audit)
            files = {name: _output_binding(temporary / (name + '.jsonl'), root, output, detail['rows'])
                     for name, detail in domains.items()}
            manifest = {'schema': SCHEMA, 'record_date': cfg.get('record_date'),
                'protocol_sha256': sha256_file(protocol), 'inputs': cfg['inputs'], 'remote_binding': binding,
                'seal_sha256': cfg['seal_sha256'], 'protection_sha256': cfg['protection_sha256'],
                'subset': {'rows': cfg['subset_rows'], 'salt': cfg['subset_salt'],
                           'selection': 'smallest SHA256(salt + colon + candidate id), original transfer order'},
                'splits': files, 'domains': domains, 'teacher_spec': _output_binding(temporary / 'teacher-spec.json', root, output),
                'data_audit': _output_binding(temporary / 'data-audit.json', root, output),
                'ready_for_exploratory_training': True, 'raw_responses_available': False,
                'native_labels_independently_reaudited': False, 'remote_plan_available': False}
            _write_json(temporary / 'manifest.json', manifest)
        # An exclusive publication lock avoids two cooperating importers replacing
        # the same destination; failed staging trees never become completed output.
        lock = output.with_name('.' + output.name + '.publish.lock')
        with lock.open('x'):
            try:
                if output.exists():
                    raise FileExistsError('complete import output already exists')
                os.rename(temporary, output)
            finally:
                lock.unlink(missing_ok=True)
        return {'passed': True, 'output': cfg['output'], 'rows': cfg['expected_rows'],
                'subset_rows': cfg['subset_rows'], 'ready_for_exploratory_training': True,
                'native_labels_independently_reaudited': False, 'manifest': manifest,
                'elapsed_seconds': time.perf_counter() - started}
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
