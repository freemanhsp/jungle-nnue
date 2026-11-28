#!/usr/bin/env python3
"""Prepare legacy-isolated train/dev/test and a nested small train split."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jungle_nnue.data.research import prepare_research
from jungle_nnue.data.development import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--legacy", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/data/research-v2.json")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        report = prepare_research(args.source, json.loads(args.config.read_text()), args.legacy, args.output)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"research preparation failed: {error}\n")
    report["run"] = {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                     "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)),
                     "elapsed_seconds": time.perf_counter() - started,
                     "config_sha256": sha256_file(args.config),
                     "code_sha256": {name: sha256_file(ROOT / name) for name in
                       ("src/jungle_nnue/data/research.py", "src/jungle_nnue/data/development.py",
                        "src/jungle_nnue/data/grouping.py", "src/jungle_nnue/data/katago_v201.py",
                        "scripts/prepare_research.py")}}
    (args.output / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for name, stats in report["splits"].items():
        print(name, stats["rows"], "rows", stats["groups"], "groups", flush=True)
    print("small train:", report["small_train"]["rows"], "rows", flush=True)
    print(args.output / "manifest.json")


if __name__ == "__main__":
    main()
