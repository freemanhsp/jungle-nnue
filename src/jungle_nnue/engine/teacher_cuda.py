"""Native CUDA build and independently identified FP32 teacher assets."""
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import time

from ..data.development import sha256_file
from .teacher import checked_sources, write_json


def code_hashes(root):
    from .teacher_v2 import code_hashes as common_hashes
    paths = ('engine/cuda/CMakeLists.txt', 'src/jungle_nnue/data/standard_teacher.py',
             'src/jungle_nnue/data/teacher_session.py', 'src/jungle_nnue/data/label_production.py',
             'src/jungle_nnue/data/label_store.py', 'src/jungle_nnue/data/label_dev_bundle.py',
             'src/jungle_nnue/data/cuda_label_dev.py', 'scripts/run_cuda_label_dev.py')
    return {**common_hashes(root), **{p: sha256_file(root / p) for p in paths}}


def checked_config(cfg):
    if (cfg.get('schema') != 'jungle-teacher-cuda-protocol-v1' or
            cfg.get('backend') != 'cuda' or cfg.get('precision') != 'fp32'):
        raise ValueError('CUDA bridge currently supports explicit FP32 protocol only')


def build(root, protocol, *, cudnn_root, architectures='89', jobs=4):
    root, protocol = Path(root).resolve(), Path(protocol).resolve()
    cfg = json.loads(protocol.read_text())
    checked_config(cfg)
    if platform.system() != 'Linux':
        raise ValueError('this CUDA build recipe requires Linux/WSL')
    if not re.fullmatch(r'[0-9]+(?:;[0-9]+)*', architectures) or not 1 <= jobs <= 16:
        raise ValueError('explicit CUDA architectures and jobs in 1..16 required')
    checked_sources(root, cfg)
    model = root / cfg['model']['path']
    if sha256_file(model) != cfg['model']['sha256']:
        raise ValueError('CUDA model differs from frozen weight')
    cmake, nvcc = shutil.which('cmake'), shutil.which('nvcc')
    if cmake is None or nvcc is None:
        raise ValueError('cmake and nvcc are required')
    output = root / cfg['output']
    output.mkdir(parents=True, exist_ok=True)
    directory = output / 'build'
    commands = [[cmake, '-S', str(root / 'engine/cuda'), '-B', str(directory),
                 '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CUDA_COMPILER=' + nvcc,
                 '-DCMAKE_CUDA_ARCHITECTURES=' + architectures,
                 '-DCUDNN_ROOT=' + str(Path(cudnn_root).resolve())],
                [cmake, '--build', str(directory), '--parallel', str(jobs)]]
    before = code_hashes(root)
    start = time.monotonic()
    deadline = start + cfg['build_seconds']
    for name, command in zip(('configure', 'compile'), commands):
        with (output / (name + '.log')).open('w') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=max(.01, deadline - time.monotonic()))
    if before != code_hashes(root):
        raise ValueError('implementation changed during CUDA build')
    binary = directory / 'teacher-bridge-v2'
    header = Path(cudnn_root) / 'include/cudnn_version.h'
    version = dict(re.findall(r'#define CUDNN_(MAJOR|MINOR|PATCHLEVEL)\s+(\d+)', header.read_text()))
    cache = (directory / 'CMakeCache.txt').read_text()
    library = Path(re.search(r'^CUDNN_LIBRARY:FILEPATH=(.+)$', cache, re.MULTILINE)[1])
    result = {'schema': 'jungle-teacher-cuda-build-v1', 'backend': 'cuda', 'precision': 'fp32',
        'binary': binary.relative_to(root).as_posix(), 'binary_sha256': sha256_file(binary),
        'code_sha256': before, 'protocol_sha256': sha256_file(protocol),
        'source_revision': cfg['source']['revision'], 'seconds': time.monotonic() - start,
        'cuda_architectures': architectures, 'commands': commands,
        'nvcc_version': subprocess.check_output([nvcc, '--version'], text=True),
        'cudnn_version': '.'.join(version[k] for k in ('MAJOR', 'MINOR', 'PATCHLEVEL')),
        'cudnn_library_path': str(library), 'cudnn_library_sha256': sha256_file(library),
        'device_index': 0, 'max_batch_size': 4, 'server_threads': 1,
        'search_threads': 1, 'symmetry': 0, 'use_nhwc': False}
    # Physical build paths and compiler/library details stay in local artifacts.
    write_json(output / 'build.json', result)
    manifest = {'schema': 'jungle-teacher-cuda-assets-v1',
        'model_path': cfg['model']['path'], 'model_sha256': cfg['model']['sha256'],
        'tuner_sha256': None, 'build_sha256': sha256_file(output / 'build.json'),
        'build': {'binary': result['binary'], 'sha256': result['binary_sha256'],
                  'bridge_sha256': sha256_file(root / 'engine/teacher_bridge.cpp')}}
    write_json(output / 'assets.json', manifest)
    return result


def assets(root, cfg):
    checked_config(cfg)
    checked_sources(root, cfg)
    output = root / cfg['output']
    manifest = json.loads((output / 'assets.json').read_text())
    built = json.loads((output / 'build.json').read_text())
    if (manifest.get('schema') != 'jungle-teacher-cuda-assets-v1' or
            manifest['build_sha256'] != sha256_file(output / 'build.json') or
            manifest['model_path'] != cfg['model']['path'] or
            manifest['model_sha256'] != cfg['model']['sha256'] or
            manifest['tuner_sha256'] is not None or
            built['backend'] != 'cuda' or built['precision'] != 'fp32' or
            manifest['build']['binary'] != built['binary'] or
            manifest['build']['sha256'] != built['binary_sha256']):
        raise ValueError('CUDA asset/build identity mismatch')
    for path, expected in built['code_sha256'].items():
        if sha256_file(root / path) != expected:
            raise ValueError('CUDA implementation changed: ' + path)
    for path, expected in ((root / built['binary'], built['binary_sha256']),
                           (root / manifest['model_path'], manifest['model_sha256']),
                           (Path(built['cudnn_library_path']), built['cudnn_library_sha256'])):
        if sha256_file(path) != expected:
            raise ValueError('CUDA binary/model changed: ' + str(path))
    return manifest, (root / manifest['model_path']).parent
