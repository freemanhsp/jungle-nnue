#!/usr/bin/env python3
"""Inspect six new local NPZ members for observation recovery eligibility."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jungle_nnue.data.recovery_audit import run, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/data/recovery-audit-v1.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    config = json.loads(args.config.read_text())
    report = run(ROOT, args.archive, config, args.output,
                 progress=lambda event: print(json.dumps(event), flush=True))
    code = ["src/jungle_nnue/data/recovery_audit.py", "src/jungle_nnue/data/katago_v201.py",
            "src/jungle_nnue/data/grouping.py", "src/jungle_nnue/data/sampling.py", "scripts/audit_recovery.py"]
    report["run"] = {"started_utc": started, "python": platform.python_version(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "code_sha256": {name: sha256(ROOT / name) for name in code}, "config_sha256": sha256(args.config),
        "teacher_calls": 0, "training_runs": 0, "command": ["python3", "scripts/audit_recovery.py",
            str(args.archive), "--config", str(args.config), "--output", str(args.output)]}
    (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report["totals"], ensure_ascii=False), flush=True)
    print("report:", args.output / "summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
