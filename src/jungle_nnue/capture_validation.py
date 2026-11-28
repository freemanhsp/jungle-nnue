"""Bounded differential check against the local unchanged capture-rule source."""

from __future__ import annotations

import json
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

from .captures import CAPTURE_SCHEMA, potential_captures
from .data.development import sha256_file
from .features import extract_features


def check_reference(dataset: Path, output: Path, root: Path) -> dict:
    if output.exists():
        raise ValueError("output already exists")
    source = root / "reference-sources/katago-animalchess"
    snapshot = json.loads((source / ".reference-provenance.json").read_text())
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise ValueError("a C++17 compiler is required for the optional source differential check")
    original = []
    for split in ("train", "dev"):
        original += [json.loads(line) for line in (dataset / (split + ".jsonl")).read_text().splitlines()]
    boards = []
    for row in original:
        extract_features(row)
        board = row["board"]
        reflected = [board[y * 7 + 6 - x] for y in range(9) for x in range(7)]
        opposite = [-board[(8 - y) * 7 + x] for y in range(9) for x in range(7)]
        boards.extend((board, reflected, opposite))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".jungle-capture-", dir=output.parent) as directory:
        staging = Path(directory)
        executable = staging / "capture-oracle"
        strip = "-Wl,-dead_strip" if platform.system() == "Darwin" else "-Wl,--gc-sections"
        command = [compiler, "-std=c++17", "-O2", "-ffunction-sections", "-fdata-sections", strip,
                   "-I", str(source / "cpp"), str(root / "tests/support/capture_oracle.cpp"),
                   str(source / "cpp/game/gamelogic.cpp"), "-o", str(executable)]
        compiled = subprocess.run(command, capture_output=True, text=True, timeout=60)
        (staging / "compile.log").write_text(compiled.stdout + compiled.stderr)
        if compiled.returncode:
            raise ValueError("reference adapter compilation failed: " + compiled.stderr[-2000:])
        payload = str(len(boards)) + "\n" + "".join(" ".join(map(str, board)) + "\n" for board in boards)
        checked = subprocess.run([str(executable)], input=payload, capture_output=True, text=True, timeout=30)
        if checked.returncode:
            raise ValueError("reference capture evaluation failed")
        lines = checked.stdout.splitlines()
        if len(lines) != len(boards):
            raise ValueError("reference row count differs")
        pair_checks = capture_pairs = 0
        for index, (board, line) in enumerate(zip(boards, lines)):
            reference = tuple(tuple(map(int, token.split(","))) for token in line.split())
            actual = potential_captures(board)
            if reference != actual:
                raise ValueError(f"capture mismatch at original/transform index {index}: {reference} != {actual}")
            positive = sum(piece > 0 for piece in board)
            negative = sum(piece < 0 for piece in board)
            pair_checks += 2 * positive * negative
            capture_pairs += len(actual)
        source_names = ["cpp/game/" + name for name in ("gamelogic.cpp", "gamelogic.h", "board.h", "boardhistory.h", "rules.h")]
        code_names = ["src/jungle_nnue/captures.py", "src/jungle_nnue/features.py",
                      "src/jungle_nnue/capture_validation.py", "scripts/check_capture_reference.py",
                      "tests/support/capture_oracle.cpp"]
        version = subprocess.run([compiler, "--version"], capture_output=True, text=True)
        report = {"schema_version": 1, "capture_schema": CAPTURE_SCHEMA,
                  "original_rows": len(original), "rows_including_transforms": len(boards),
                  "transforms": ["original", "x reflection", "y reflection and side swap"],
                  "occupied_enemy_pair_checks": pair_checks, "capture_pairs": capture_pairs, "mismatches": 0,
                  "source_revision": snapshot.get("commit"),
                  "source_sha256": {name: sha256_file(source / name) for name in source_names},
                  "code_sha256": {name: sha256_file(root / name) for name in code_names},
                  "dataset_manifest_sha256": sha256_file(dataset / "manifest.json"),
                  "compiler": version.stdout.splitlines()[0],
                  "compile_log_sha256": sha256_file(staging / "compile.log"),
                  "scope": "unchanged GameLogic::isLegal scoring0 stage1 occupied enemy targets; minimal board adapter; no history, terminal, search or full-engine validation"}
        (staging / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        if output.exists():
            raise ValueError("output appeared during check")
        staging.rename(output)
    return report
