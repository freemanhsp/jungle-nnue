#!/usr/bin/env python3
"""Persistent standard-label production command."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.label_production import main

if __name__ == '__main__':
    raise SystemExit(main())
