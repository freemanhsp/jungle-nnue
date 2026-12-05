"""Use the local board through compact JSON instead of browser snapshots."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from jungle_nnue.playground_agent import main

if __name__ == '__main__':
    raise SystemExit(main())
