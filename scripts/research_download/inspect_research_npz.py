#!/usr/bin/env python3
"""Inspect small KataGomo NPZ samples with the standard library; no training/pickle."""
import argparse
import array
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import zipfile


def read_array(source, name, expected_type):
    info = source.getinfo(name)
    if info.file_size > 128 * 2**20:
        raise ValueError(f"Array too large for sample inspection: {name}")
    with source.open(info) as stream:
        if stream.read(6) != b"\x93NUMPY":
            raise ValueError("Not an NPY array")
        version = stream.read(2)
        size_type = "<H" if version[0] == 1 else "<I"
        length = struct.unpack(size_type, stream.read(struct.calcsize(size_type)))[0]
        if length > 65536:
            raise ValueError("NPY header too large")
        header = ast.literal_eval(stream.read(length).decode("utf-8"))
        if header["descr"] != expected_type or header["fortran_order"]:
            raise ValueError(f"Unexpected dtype/order: {name}")
        data = stream.read()
    itemsize = 4 if expected_type == "<f4" else 1
    if len(data) != math.prod(header["shape"]) * itemsize:
        raise ValueError("NPY byte count differs from shape")
    if itemsize == 4:
        values = array.array("f")
        values.frombytes(data)
        if sys.byteorder != "little":
            values.byteswap()
        data = values
    return header, data


def inspect(path):
    with zipfile.ZipFile(path) as source:
        gh, g = read_array(source, "globalInputNC", "<f4")
        th, t = read_array(source, "globalTargetsNC", "<f4")
        bh, b = read_array(source, "binaryInputNCHWPacked", "|u1")
        n = gh["shape"][0]
        if gh["shape"] != (n, 64) or th["shape"] != (n, 64) or bh["shape"] != (n, 48, 11):
            raise ValueError("This inspector expects V201 inputs padded to 9x9")
        stages, rules, outcomes, flags = Counter(), Counter(), Counter(), Counter()
        games = set()
        utility = []
        for i in range(n):
            o = i * 64
            stages[int(g[o])] += 1
            scoring = int(g[o+6]) + 2 * int(g[o+7])
            draw = "count" if g[o+26] else "weight" if g[o+27] else "draw"
            loop = next((x for c, x in [(28, "none"), (29, "repeatend"), (30, "twoone"), (31, "fivetwo")] if g[o+c]), "seventhree")
            rules[(scoring, draw, loop)] += 1
            outcome = tuple(round(t[o+k], 5) for k in (0, 1, 2))
            outcomes[outcome] += 1
            if draw == "draw":
                flags["draw_rule_rows"] += 1
                flags["draw_rule_soft_outcomes"] += int(outcome not in ((1,0,0), (0,1,0), (0,0,1)))
            games.add(tuple(int(t[o+k]) for k in range(41, 47)))
            utility.append(g[o+25])
            for key, column in [("maxmoves_enabled", 8), ("no_capture_limit_enabled", 15)]:
                flags[key] += int(g[o+column])
            flags["hit_turn_limit"] += int(t[o+52])
            flags["zero_row_weight"] += int(t[o+25] == 0)
            flags["precomputed_result_flag"] += int(g[o+2]+g[o+3]+g[o+4] > 0)
        def active(plane):
            bits = b[plane*11:(plane+1)*11]
            return [i for i in range(81) if bits[i//8] & (128 >> (i%8))]
        result = {
            "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": n,
            "array_expansion_bytes": sum(i.file_size for i in source.infolist()), "stages": dict(stages),
            "rules": [{"scoring": k[0], "draw": k[1], "loop": k[2], "rows": v} for k,v in sorted(rules.items())],
            "outcome_targets": [{"wln": k, "rows": v} for k,v in sorted(outcomes.items())],
            "unique_game_hashes": len(games), "flags": dict(flags),
            "draw_utility_min_max": [min(utility), max(utility)],
            "first_row": {"mask_squares": active(0), "own_den": active(17), "opponent_den": active(18),
                          "spatial_history_active_bits": sum(len(active(x)) for x in range(22,36)),
                          "outcome": list(t[0:3]), "immediate_search_target": list(t[16:19]),
                          "raw_nn_winloss": t[57], "turn_index": t[51], "stage": g[0]},
        }
        return result, games


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results, games = [], []
    for path in args.samples:
        result, identifiers = inspect(path)
        results.append(result)
        games.append(identifiers)
    result = {"sample_only": True, "files": results,
              "shared_game_hashes_between_first_two_samples": len(games[0] & games[1]) if len(games) > 1 else None}
    text = json.dumps(result, ensure_ascii=False, indent=2)+"\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
