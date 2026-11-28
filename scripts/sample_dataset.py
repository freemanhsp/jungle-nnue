#!/usr/bin/env python3
"""Select offline development shards from the previously verified selfplay ZIP."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from jungle_nnue.data.sampling import sample_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/data/development-v1.json")
    parser.add_argument("--verification", type=Path, default=PROJECT_ROOT / "docs/references/dataset-verification.json")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        verification = json.loads(args.verification.read_text(encoding="utf-8"))
        report = sample_archive(args.archive, config, verification, args.output)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(1, f"sampling failed: {error}\n")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    report["run"] = {"git_head": head.stdout.strip(),
                     "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                     "code_sha256": {name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
                        for name in ("src/jungle_nnue/data/sampling.py", "scripts/sample_dataset.py")}}
    (args.output / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"selected {len(report['members'])} members, {report['sample_bytes']} bytes")
    print(args.output / "manifest.json")


if __name__ == "__main__":
    main()
