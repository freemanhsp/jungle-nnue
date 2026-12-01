#!/usr/bin/env python3
from pathlib import Path
from jungle_nnue.transfer_depth_plan import prepare
print(prepare(Path(__file__).resolve().parents[1]))
