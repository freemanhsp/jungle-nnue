"""Run or resume frozen capacity/restart common-search matches."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jungle_nnue.capacity_restart_matches import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    result = run(Path(__file__).resolve().parents[1], args.protocol)
    print(json.dumps({k: v for k, v in result.items() if k not in ("games", "code_sha256", "players")}, ensure_ascii=False))
    if not result["complete"]:
        sys.exit(2)
