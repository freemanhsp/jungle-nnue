#!/usr/bin/env python3
"""Prepare isolated train/dev JSONL from bounded, recorded V201 samples."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from jungle_nnue.data.development import prepare_development


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/data/development-v1.json")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        report = prepare_development(args.source, config, args.output)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
        parser.exit(1, f"preparation failed: {error}\n")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    report["run"] = {"git_head": head.stdout.strip(),
                     "elapsed_seconds": round(time.perf_counter() - started, 3),
                     "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                     "code_sha256": {name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
                        for name in ("src/jungle_nnue/data/development.py", "src/jungle_nnue/data/grouping.py",
                                     "src/jungle_nnue/data/katago_v201.py", "scripts/prepare_development.py")}}
    (args.output / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, stats in report["splits"].items():
        print(f"{name}: {stats['rows']} rows, {stats['games']} games, {stats['targets']}")
    print("overlap:", report["split_overlap"])
    print(args.output / "manifest.json")


if __name__ == "__main__":
    main()
