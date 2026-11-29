#!/usr/bin/env python3
"""Prepare isolated reserved data and check known train/dev graph bridges."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jungle_nnue.data.pikafish_reserve import prepare_task


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("old-source", "new-source", "legacy", "previous", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    try:
        report = prepare_task(args.old_source, args.new_source, args.legacy, args.previous, args.output)
        print({k: {s: v for s, v in value.items() if s in ("rows", "games", "groups")} for k, value in report["splits"].items()})
        print("known train/dev bridges", len(report["new_graph_known_train_dev_bridge_components"]))
    except (ValueError, KeyError, OSError) as error:
        p.exit(1, f"task preparation failed: {error}\n")


if __name__ == "__main__":
    main()
