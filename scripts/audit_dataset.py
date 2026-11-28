#!/usr/bin/env python3
"""Run a bounded, offline V201 semantic audit from a source checkout."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import zipfile

# Checkout entry only; reusable logic always uses package imports.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jungle_nnue.data.audit import audit_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/data/katago-v201-audit.json")
    parser.add_argument("--output", type=Path, required=True, help="new run directory; existing directories are preserved")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a new run directory")
    start = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        report, examples = audit_dataset(args.samples, config)
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        parser.exit(1, f"audit failed: {error}\n")
    code_files = [PROJECT_ROOT / p for p in ("src/jungle_nnue/data/katago_v201.py",
                  "src/jungle_nnue/data/audit.py", "scripts/audit_dataset.py")]
    git_result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    report["run"] = {
        "started_utc": timestamp, "elapsed_seconds": round(time.perf_counter() - start, 3),
        "python": platform.python_version(), "platform": platform.platform(),
        "git_head": git_result.stdout.strip() if git_result.returncode == 0 else None,
        "working_tree_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
        "code_sha256": {p.relative_to(PROJECT_ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "command": ["python3", "scripts/audit_dataset.py", *[p.as_posix() for p in args.samples],
                    "--config", args.config.resolve().relative_to(PROJECT_ROOT).as_posix()
                    if args.config.resolve().is_relative_to(PROJECT_ROOT) else args.config.as_posix(),
                    "--output", args.output.as_posix()],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output / "examples.jsonl").open("w", encoding="utf-8") as output:
        for example in examples:
            output.write(json.dumps(example, ensure_ascii=False) + "\n")
    print(f"checked={report['checked_rows']} valid={report['valid_observation_rows']} invalid={report['invalid_rows']}")
    for name, stats in report["profiles"].items():
        print(f"{name}: {stats['rows']} rows, {stats['grouping']['connected_components']} grouped components")
    print(f"report: {args.output / 'summary.json'}")
    return 1 if report["invalid_rows"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
