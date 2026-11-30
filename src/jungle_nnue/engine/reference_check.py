"""Bounded source differential of moves, NONE adjudication and V201 context."""

import json
from pathlib import Path
import platform
import random
import shutil
import subprocess
import tempfile

from ..data.development import sha256_file
from .context import common_globals
from .rules import Position, Rules, adjudicate, initial_position, legal_moves, play, raw_moves


def check_reference(root: Path, protocol: dict, output: Path) -> dict:
    if output.exists():
        raise ValueError("preserve existing source evidence")
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        raise ValueError("source check needs a local C++17 compiler")
    source = root / "reference-sources/katago-animalchess"
    cases = [Position.from_dict(c["position"]) for c in protocol["cases"]]
    rows = []
    for p in cases:
        rows.extend((p, Position(tuple(-p.board[(8-y)*7+x] for y in range(9) for x in range(7)), -p.side)))
    rng = random.Random(8128)
    p = initial_position()
    for _ in range(240):
        rows.append(p)
        moves = legal_moves(p)
        p = play(p, rng.choice(moves)) if moves else initial_position()
        if adjudicate(p) is not None:
            rows.append(p)
            p = initial_position()
    for ply, quiet, rules in ((399,199,Rules()), (400,200,Rules()), (400,0,Rules()),
                              (201,200,Rules()), (0,0,Rules(0,0)), (3,2,Rules(3,2))):
        rows.append(Position(cases[0].board, 1, ply, quiet, rules))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="jungle-rule-oracle-") as folder:
        binary = Path(folder) / "oracle"
        strip = "-Wl,-dead_strip" if platform.system() == "Darwin" else "-Wl,--gc-sections"
        command = [compiler,"-std=c++17","-O2","-ffunction-sections","-fdata-sections",strip,
                   "-I",str(source / "cpp"),str(root / "tests/support/rules_oracle.cpp"),
                   str(source / "cpp/game/gamelogic.cpp"),str(source / "cpp/neuralnet/nninputs.cpp"),
                   "-o",str(binary)]
        compiled = subprocess.run(command,capture_output=True,text=True,timeout=60)
        if compiled.returncode:
            raise ValueError("oracle compile failed: " + compiled.stderr[-4000:])
        payload = str(len(rows)) + "\n" + "".join(
            " ".join(map(str,[p.side,p.ply,p.no_capture,p.rules.max_plies,p.rules.max_no_capture,*p.board])) + "\n"
            for p in rows)
        run = subprocess.run([str(binary)],input=payload,capture_output=True,text=True,timeout=30)
        if run.returncode or len(run.stdout.splitlines()) != len(rows):
            raise ValueError("oracle execution failed: " + run.stderr[-1000:])
        choices = 0
        max_error = 0.
        for p, line in zip(rows,run.stdout.splitlines()):
            oracle = json.loads(line)
            moves = [m.to_list() for m in raw_moves(p)]
            if moves != oracle['moves']:
                raise ValueError("source move mismatch")
            choices += sum(piece*p.side > 0 for piece in p.board)*63
            result = adjudicate(p)
            if oracle['winner'] != (2 if result is None else result.winner):
                raise ValueError("source terminal mismatch")
            max_error = max(max_error,max(abs(a-b) for a,b in zip(common_globals(p),oracle['globals'])))
        if max_error != 0:
            raise ValueError("source context differs from float32 encoding")
    names = ['cpp/game/gamelogic.cpp','cpp/game/board.cpp','cpp/game/boardhistory.cpp',
             'cpp/game/rules.cpp','cpp/neuralnet/nninputs.cpp','cpp/neuralnet/nninputs.h',
             'cpp/game/board.h','cpp/game/boardhistory.h','cpp/game/rules.h','cpp/game/gamelogic.h']
    report = {'schema':'jungle-rule-source-check-v1','positions':len(rows),
              'source_target_candidates':choices,'mismatches':0,'max_context_error':max_error,
              'source_revision':json.loads((source/'.reference-provenance.json').read_text())['commit'],
              'source_sha256':{name:sha256_file(source/name) for name in names},
              'adapter_sha256':sha256_file(root/'tests/support/rules_oracle.cpp'),
              'compiler':subprocess.run([compiler,'--version'],capture_output=True,text=True).stdout.splitlines()[0],
              'scope':'unchanged scoring0 stage1 legality, NONE post-move terminal and V201 input; minimal board/history adapter, no network or source state evolution; no-moves uses forced-pass equivalence'}
    output.write_text(json.dumps(report,indent=2)+"\n")
    return report
