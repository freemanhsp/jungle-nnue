#!/usr/bin/env python3
"""Download bounded supplementary source resources from the project root."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.supplementary_download import main

if __name__ == '__main__':
    raise SystemExit(main())
