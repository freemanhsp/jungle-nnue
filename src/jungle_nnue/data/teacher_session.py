"""Saved, deadline-bounded interactive transport for the frozen native teacher."""
import json
import selectors
import subprocess
import time

from .development import sha256_file
from .standard_teacher import assets
from ..engine.teacher_v2 import audit


class TeacherSession:
    def __init__(self, root, cfg, folder, deadline):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=False)
        self.deadline = deadline
        built = json.loads((root / cfg['output'] / 'build.json').read_text())
        for path, expected in built['code_sha256'].items():
            if sha256_file(root / path) != expected:
                raise ValueError('teacher implementation changed: ' + path)
        binary = root / built['binary']
        if sha256_file(binary) != built['binary_sha256']:
            raise ValueError('teacher binary changed')
        _, base = assets(root, cfg)
        self.requests = (folder / 'requests.jsonl').open('w')
        self.responses = (folder / 'responses.jsonl').open('w')
        self.errors = (folder / 'stderr.log').open('w')
        self.ids = set()
        self.process = subprocess.Popen([str(binary), '--gpu', str(base / 'b10c384nbt.bin.gz'),
            str(base / 'opencl-default-fp32.txt'), str(folder / 'local-cache')],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors, text=True, bufsize=1)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)

    def ask(self, request, *, independent=False):
        if request['id'] in self.ids:
            raise ValueError('duplicate interactive request')
        self.ids.add(request['id'])
        line = json.dumps(request, separators=(',', ':')) + '\n'
        self.requests.write(line); self.requests.flush()
        self.process.stdin.write(line); self.process.stdin.flush()
        remaining = self.deadline - time.perf_counter()
        if remaining <= 0 or not self.selector.select(remaining):
            raise TimeoutError('teacher session deadline')
        line = self.process.stdout.readline()
        self.responses.write(line); self.responses.flush()
        if not line:
            raise ValueError('teacher process ended without a response')
        response = json.loads(line)
        audit(request, response, independent=independent)
        return response

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=10)
        self.selector.close()
        for stream in (self.requests, self.responses, self.errors, self.process.stdout):
            stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
