"""Frozen variable-width restart comparisons with bounded, resumable games."""
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from .data.development import sha256_file
from .data.katago_v201 import board_family
from .data.supervision_study import committed_config
from .engine.context import observation
from .engine.evaluation import handcrafted
from .engine.game import Game
from .features import FEATURE_SCHEMA, extract_features
from .inference import CPUModel
from .leaf_transfer_matches import FastEvaluator, play_game, audit_game, game_metrics
from .pikafish_transfer.inference import TransferCPU
from .restart_matches import _path, _write, _binding, _merge, make_openings, inventory, summarize

SCHEMA = "jungle-capacity-restart-matches-v1"


class WideF1Evaluator:
    """F1 equations at the declared width; no small-vector BLAS worker pool."""

    def __init__(self, document, expected_spec, expected_provenance):
        if document.get("provenance") != expected_provenance:
            raise ValueError("portable model provenance differs")
        if (expected_spec.get("kind") != "f1"
                or set(expected_spec) - {"kind", "hidden"}):
            raise ValueError("unsupported F1 match specification")
        checked = CPUModel(document)
        if checked.hidden != expected_spec.get("hidden", 64) or checked.feature_schema != FEATURE_SCHEMA:
            raise ValueError("portable F1 width or feature schema differs")
        self.spec = dict(expected_spec)
        self.weights = {k: np.asarray(v, dtype=np.float64) for k, v in document["weights"].items()}

    def predict(self, record):
        item = extract_features(record); w = self.weights
        a = w["hidden_bias"] + w["pieces"][list(item.active_ids)].sum(axis=0)
        a += np.einsum("ij,j->i", w["context"], item.common_globals, optimize=False)
        logits = np.einsum("ij,j->i", w["output"], np.clip(a, 0., 1.), optimize=False) + w["output_bias"]
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite match evaluator logits")
        exponents = np.exp(logits - logits.max())
        return tuple(float(v) for v in exponents / exponents.sum())

    def probabilities(self, position):
        return self.predict(observation(position, check_terminal=False))

    def __call__(self, position):
        win, loss, _ = self.probabilities(position)
        return win - loss


def normalize_config(cfg):
    """Validate the frozen inventory without coupling it to training internals."""
    m = cfg["matches"]; players = cfg["players"]
    pairs = m["pairs"]; names = set(players) | {"handcrafted"}
    if (cfg.get("schema") != SCHEMA or not players or "handcrafted" in players
            or not pairs or any(len(p) != 2 or p[0] == p[1] or not set(p) <= names for p in pairs)
            or len({tuple(sorted(p)) for p in pairs}) != len(pairs)
            or set(players) - {n for p in pairs for n in p}
            or m["model_seed"] != 1729 or m["max_depth"] != 2
            or type(m["seed"]) is not int or m["seed"] < 0
            or type(m["count"]) is not int or not 1 <= m["count"] <= 8 or m["plies"] != 16
            or type(m["max_nodes"]) is not int or not 1 <= m["max_nodes"] <= 250000
            or not math.isfinite(m["time_limit"]) or not 0 < m["time_limit"] <= 10
            or not 60 < m["seconds"] <= 3600
            or type(m["nodes"]) is not int or not 0 < m["nodes"] <= 40000000
            or type(m["artifact_bytes"]) is not int or not 0 < m["artifact_bytes"] <= 600000000):
        raise ValueError("frozen match inventory or resource limits differ")
    for player in players.values():
        if (player["binding"].get("seed") != m["model_seed"]
                or type(player["binding"].get("step")) is not int or player["binding"]["step"] < 0):
            raise ValueError("all match players must use the predeclared seed and selected step")
    return {**cfg, "opening_seed": m["seed"], "opening_count": m["count"],
            "opening_plies": m["plies"], "pairs": pairs,
            "search": {k: m[k] for k in ("max_depth", "max_nodes", "time_limit")},
            "limits": {k: m[k] for k in ("seconds", "nodes", "artifact_bytes")}}


def _models(root, cfg):
    # The aggregate result and each selected export are independently frozen.
    result = json.loads(_binding(root, cfg["training_result"]).read_text())
    if result.get("schema") != "jungle-capacity-restart-training-result-v1":
        raise ValueError("unexpected training result schema")
    models = {"handcrafted": handcrafted}; portable = {}
    for name, item in cfg["players"].items():
        matches = [t for t in result["trials"] if t["condition"] == name
                   and t["seed"] == item["binding"]["seed"]]
        if (len(matches) != 1 or any(matches[0][key] != item[key]
                for key in ("path", "sha256", "spec", "binding"))
                or matches[0]["selected_step"] != item["binding"]["step"]):
            raise ValueError("player differs from the selected training trial")
        document = json.loads(_binding(root, item).read_text())
        if item["spec"]["kind"] == "f1":
            models[name] = WideF1Evaluator(document, item["spec"], item["binding"])
            portable[name] = CPUModel(document)
        elif item["spec"]["kind"] == "transfer":
            models[name] = FastEvaluator(document, item["spec"], item["binding"])
            portable[name] = TransferCPU(document)
        else:
            raise ValueError("unsupported frozen player kind")
    return models, portable


def _data_config(root, cfg):
    value = cfg["data_protocol"]
    if isinstance(value, dict):
        path = _binding(root, value)
        data = json.loads(path.read_text())
    else:
        path = _path(root, value)
        data = committed_config(root, path)
    return data, {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}


def run(root, protocol):
    root = Path(root); protocol = Path(protocol)
    if not protocol.is_absolute():
        protocol = root / protocol
    cfg = normalize_config(committed_config(root, protocol))
    base = _path(root, cfg["output"]); base.mkdir(parents=True, exist_ok=True)
    lock = base / "RUNNING"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        return _run_locked(root, protocol, cfg, base)
    finally:
        lock.unlink()


def _run_locked(root, protocol, cfg, base):
    started = time.perf_counter()
    data, data_binding = _data_config(root, cfg)
    source = sorted((root / "src/jungle_nnue").rglob("*.py"))
    identity = {"protocol_sha256": sha256_file(protocol), "training_result": cfg["training_result"],
                "data_protocol": data_binding, "players": cfg["players"],
                "code_sha256": {p.relative_to(root).as_posix(): sha256_file(p) for p in source}}
    state_path = base / "progress.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        **identity, "elapsed_seconds": 0., "lost_node_reserve": 0, "active": False}
    if any(state[k] != v for k, v in identity.items()):
        raise ValueError("resume inputs/code changed")
    if state["active"]:
        # At most 25 uncheckpointed searches; charge conservative crash reserves.
        state["elapsed_seconds"] += max(0., time.time() - state["updated_wall"])
        state["lost_node_reserve"] += 25 * cfg["search"]["max_nodes"]
    elapsed_before = state["elapsed_seconds"]
    deadline = started + cfg["limits"]["seconds"] - elapsed_before
    models, portable = _models(root, cfg)
    forbidden = set()
    for key in ("natural", "r10000", "dev"):
        with _binding(root, data["inputs"][key]).open() as stream:
            for line in stream:
                row = json.loads(line)
                forbidden.add(board_family(row["board"], 0, "draw", "none"))
    opening_document = make_openings(cfg, forbidden); opening_path = base / "openings.json"
    if opening_path.exists() and json.loads(opening_path.read_text()) != opening_document:
        raise ValueError("opening identities or metadata isolation changed")
    _write(opening_path, opening_document)
    openings = [r["log"] for r in opening_document["games"]]
    forward = []
    for opening_index, opening in enumerate(openings):
        # Last two states cover both sides at every opening.
        for offset, position in enumerate(Game.replay(opening).positions[-2:]):
            record = observation(position, check_terminal=False)
            for name in cfg["players"]:
                if time.perf_counter() >= deadline:
                    raise TimeoutError("cumulative match budget exceeded during forward audit")
                actual = models[name].predict(record); expected = portable[name].predict(record)
                error = max(abs(a-b) for a, b in zip(actual, expected))
                forward.append({"opening_index": opening_index, "offset_from_penultimate": offset,
                                "player": name, "probabilities": actual, "portable": expected, "error": error})
                if error > 1e-10:
                    raise ValueError("fast/portable forward differs")
    _write(base / "forward.json", {"checks": forward})
    del portable
    folder = base / "games"; folder.mkdir(exist_ok=True); games = []; used = state["lost_node_reserve"]

    def progress(active):
        state.update(elapsed_seconds=elapsed_before + time.perf_counter()-started,
                     updated_wall=time.time(), active=active, charged_nodes=used)
        _write(state_path, state)
        if sum(p.stat().st_size for p in base.rglob("*") if p.is_file()) > cfg["limits"]["artifact_bytes"]:
            raise ValueError("match artifact budget exceeded")

    progress(False)
    assignments = inventory(cfg)
    for assignment in assignments:
        path = folder / (assignment["id"] + ".json"); receipt = folder / (assignment["id"] + "-audit.json")
        opening = openings[assignment["opening_index"]]
        previous = json.loads(path.read_text()) if path.exists() else None
        prior_nodes = game_metrics(previous)["nodes"] if previous else 0
        used += prior_nodes
        if previous and receipt.exists():
            audit = json.loads(receipt.read_text())
            if audit["game_sha256"] != sha256_file(path) or audit["identity"] != identity:
                raise ValueError("saved audited game changed")
        elif previous:
            verified = audit_game(previous, opening, assignment, cfg["search"], models, deadline)
            _write(receipt, {"identity": identity, "game_sha256": sha256_file(path), "verification": verified})
        if not previous or not previous["complete"]:
            if time.perf_counter() + 60 >= deadline or used >= cfg["limits"]["nodes"]:
                break
            if previous and previous["stop_reason"] == "incomplete_depth":
                raise ValueError("inspect failed common-depth search before resuming")
            progress(True)

            def checkpoint(part):
                _write(path, _merge(part, previous, opening)); progress(True)

            current, _ = play_game(previous["log"] if previous else opening, assignment, models,
                cfg["search"], deadline-60, cfg["limits"]["nodes"]-used, checkpoint)
            current = _merge(current, previous, opening); _write(path, current)
            used += game_metrics(current)["nodes"] - prior_nodes
            progress(False)
            verified = audit_game(current, opening, assignment, cfg["search"], models, deadline)
            _write(receipt, {"identity": identity, "game_sha256": sha256_file(path), "verification": verified})
        else:
            current = previous
        games.append({**assignment, **game_metrics(current), "path": path.relative_to(root).as_posix(),
                      "sha256": sha256_file(path)})
        progress(False)
        print("match", assignment["id"], current["log"]["result"], flush=True)
        if not current["complete"]:
            break
    _binding(root, cfg["training_result"])
    for item in cfg["players"].values():
        _binding(root, item)
    progress(False)
    result = {**identity, "schema": SCHEMA, "games": games,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "complete": len(games) == len(assignments) and all(g["complete"] for g in games),
        "expected_games": len(assignments), "summary": summarize(games, cfg["pairs"]),
        "charged_nodes": used, "elapsed_seconds": state["elapsed_seconds"],
        "maximum_forward_difference": max(r["error"] for r in forward),
        "forward_sha256": sha256_file(base / "forward.json"),
        "opening_sha256": sha256_file(opening_path), "isolation_families": len(forbidden),
        "training_performed": False, "confirmation_opened": False}
    _write(base / "result.json", result)
    return result
