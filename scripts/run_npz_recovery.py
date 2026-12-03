#!/usr/bin/env python3
"""Continue the bounded NPZ recovery and teacher-label pipeline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.npz_recovery_pipeline import main

if __name__ == '__main__':
    raise SystemExit(main())
