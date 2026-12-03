#!/usr/bin/env python3
"""Recover the pinned NPZ archive into a sealed teacher-label registry."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.npz_recovery import main

if __name__ == '__main__':
    raise SystemExit(main())
