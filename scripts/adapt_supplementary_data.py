#!/usr/bin/env python3
"""Decode locally held supplementary sources without network, labels or training."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.supplementary_adaptation import main

if __name__ == '__main__':
    main()
