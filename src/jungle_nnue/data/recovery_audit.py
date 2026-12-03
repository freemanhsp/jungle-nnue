"""Bounded observation recovery statistics, never a complete-state importer."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import zipfile

from .grouping import GameGroups
from .katago_v201 import DataFormatError, board_family, decode_row, iter_npz_rows, _read_header
from .sampling import sample_archive

TARGET = (0, "draw", "none")
COHORTS = ("old_candidates", "same_rules_extra_stage0", "other_rules_stage0", "stage1")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def prior_members(root, evidence):
    """Use saved coverage only, not protected raw observations or labels."""
    recap = json.loads((root / evidence).read_text())
    members = set()
    hashes = {evidence: sha256(root / evidence)}
    for batch in recap["source_batches"]:
        name = batch["evidence"]
        digest = sha256(root / name)
        if recap["evidence_sha256"].get(name) != digest:
            raise ValueError("saved coverage evidence changed: " + name)
        hashes[name] = digest
        data = json.loads((root / name).read_text())
        members.update(m["archive_member"] for m in data[batch.get("inventory", "members")])
    extra = recap["additional_globals_only_audit"]
    name = extra["evidence"]
    hashes[name] = sha256(root / name)
    if hashes[name] != recap["evidence_sha256"][name]:
        raise ValueError("globals-only evidence changed")
    members.update(m["member"] for m in extra["extra_unique_members"])
    if len(members) != recap["combined_inspection_coverage"]["unique_npz_members"]:
        raise ValueError("prior coverage count differs")
    return members, hashes


def classify(obs):
    """Disjoint tiers among observations passing standard inventory."""
    if not obs.standard_inventory:
        return None
    if obs.stage == 1:
        return "stage1"
    if (obs.scoring, obs.draw, obs.loop) != TARGET:
        return "other_rules_stage0"
    if (obs.target_origin == "main_game" and not obs.hit_turn_limit
            and obs.row_weight > 0 and not any(obs.history)
            and obs.outcome in ((1, 0, 0), (0, 1, 0), (0, 0, 1))):
        return "old_candidates"
    return "same_rules_extra_stage0"


class Cohort:
    def __init__(self):
        self.rows = 0
        self.groups = GameGroups()
        self.pieces = Counter()
        self.rules = Counter()
        self.context = Counter()
        self.origins = Counter()
        self.geometry = Counter()

    def add(self, obs, raw):
        self.rows += 1
        # All candidates are considered under the target profile here, so
        # source-rule differences cannot hide identical board/mirror families.
        self.groups.add(obs.game_hash, board_family(obs.board, *TARGET))
        self.pieces[sum(p != 0 for p in obs.board)] += 1
        self.rules[f"{obs.scoring}/{obs.draw}/{obs.loop}"] += 1
        self.origins[obs.target_origin] += 1
        for key, flag in (
            ("source_total_limit_enabled", raw.globals[8] == 1),
            ("source_no_capture_limit_enabled", raw.globals[15] == 1),
            ("source_history_nonempty", any(obs.history)),
            ("source_utility_exact_zero", obs.draw_utility == 0),
            ("source_advantage_disabled", raw.globals[23] == 0 and raw.globals[24] == 0),
            ("source_neutral_utility_and_advantage", obs.draw_utility == 0
                and raw.globals[23] == 0 and raw.globals[24] == 0),
            ("source_hit_generator_limit", obs.hit_turn_limit),
            ("source_nonpositive_weight", obs.row_weight <= 0),
            ("source_non_one_hot_target", obs.outcome not in ((1, 0, 0), (0, 1, 0), (0, 0, 1))),
        ):
            self.context[key] += int(bool(flag))
        river = (y * 7 + x for y in (3, 4, 5) for x in (1, 2, 4, 5))
        self.geometry["rat_in_river"] += int(any(abs(obs.board[s]) == 1 for s in river))
        self.geometry["piece_adjacent_to_a_den"] += int(any(obs.board[s] for s in (2, 4, 10, 52, 58, 60)))
        adjacent_enemy = any(obs.board[s] * obs.board[t] < 0
            for s in range(63) for t in (s + 1, s + 7)
            if t < 63 and (t != s + 1 or s % 7 != 6))
        self.geometry["adjacent_opposing_pieces"] += int(adjacent_enemy)

    def report(self):
        return {"rows": self.rows, "grouping": self.groups.report(),
                "piece_counts": dict(sorted(self.pieces.items())),
                "source_rules": dict(sorted(self.rules.items())),
                "source_origins": dict(self.origins), "source_context": dict(self.context),
                "coarse_geometry": dict(self.geometry)}


def audit_samples(directory, manifest, *, max_rows_per_file=50000, max_seconds=180, progress=None):
    if type(max_rows_per_file) is not int or not 1 <= max_rows_per_file <= 50000:
        raise ValueError("invalid per-file row bound")
    if type(max_seconds) is not int or not 1 <= max_seconds <= 180:
        raise ValueError("invalid wall-clock bound")
    if not 1 <= len(manifest["members"]) <= 6:
        raise ValueError("audit accepts at most six members")
    started = time.monotonic()
    cohorts = {name: Cohort() for name in (*COHORTS, "all_stage0", "all_inventory") }
    errors = Counter()
    totals = Counter()
    files = []
    stage0_families = set()
    stage1_families = set()
    for member in manifest["members"]:
        path = directory / member["path"]
        if sha256(path) != member["sha256"]:
            raise ValueError("sample bytes changed")
        with zipfile.ZipFile(path) as z:
            matches = [n for n in z.namelist() if n in ("globalInputNC", "globalInputNC.npy")]
            if len(matches) != 1:
                raise ValueError("ambiguous global array")
            with z.open(matches[0]) as stream:
                container_rows = _read_header(stream, "<f4", (64,), z.getinfo(matches[0]).file_size)
        counts = Counter()
        for index, raw in iter_npz_rows(path, max_rows=max_rows_per_file):
            if index % 1000 == 0 and time.monotonic() - started > max_seconds:
                raise TimeoutError("recovery audit exceeded frozen budget")
            counts["checked_rows"] += 1
            try:
                obs = decode_row(raw)
            except DataFormatError as error:
                errors[error.code] += 1
                counts["invalid_observation_rows"] += 1
                continue
            counts["valid_observation_rows"] += 1
            name = classify(obs)
            if name is None:
                counts["nonstandard_inventory_rows"] += 1
                continue
            counts[name] += 1
            counts["inventory_compatible_rows"] += 1
            cohorts[name].add(obs, raw)
            cohorts["all_inventory"].add(obs, raw)
            family = board_family(obs.board, *TARGET)
            if obs.stage == 0:
                cohorts["all_stage0"].add(obs, raw)
                stage0_families.add(family)
            else:
                stage1_families.add(family)
        totals.update(counts)
        files.append({**member, "container_rows": container_rows, **dict(counts),
                      "all_rows_semantically_inspected": counts["checked_rows"] == container_rows,
                      "numeric_arrays_crc_checked": counts["checked_rows"] == container_rows})
        if progress:
            progress({"member": member["archive_member"], **dict(counts),
                      "elapsed_seconds": round(time.monotonic() - started, 3)})
    report = {"schema": "jungle-observation-recovery-audit-v1", "target_profile": list(TARGET),
              "totals": dict(totals), "invalid_observation_codes": dict(errors), "files": files,
              "cohorts": {name: cohort.report() for name, cohort in cohorts.items()},
              "stage1_board_family_overlap": {"with_stage0": len(stage1_families & stage0_families),
                  "only_stage1": len(stage1_families - stage0_families)},
              "complete_target_states_verified": None, "train_eligible_new_rows_verified": None,
              "scope": "Observation/board eligibility only. No original full-history/counter recovery, standard-start reachability, teacher labels, historical role graph, or training export. Source game hashes/components are sample-only.",
              "elapsed_seconds": round(time.monotonic() - started, 3)}
    return report


def run(root, archive, config, output, progress=None):
    if output.exists():
        raise ValueError("output already exists")
    excluded, evidence_hashes = prior_members(root, config["coverage_evidence"])
    selected = config["selected_archive_members"]
    if set(selected) & excluded or len(selected) != 6 or len(set(selected)) != 6:
        raise ValueError("expected six previously untouched members")
    if config["files_per_period"] != 2 or len(config["training_steps"]) != 3:
        raise ValueError("expected two members from each of three periods")
    if config["max_sample_bytes"] > 96 * 2**20:
        raise ValueError("sample byte bound exceeds audit budget")
    with zipfile.ZipFile(archive) as z:
        outer_compressed_bytes = sum(z.getinfo(n).compress_size for n in selected)
        if sum(z.getinfo(n).file_size for n in selected) > config["max_sample_bytes"]:
            raise ValueError("selected containers exceed total byte budget")
    verification = json.loads((root / "docs/references/dataset-verification.json").read_text())
    selection_config = {**config, "excluded_archive_members": sorted(excluded)}
    manifest = sample_archive(archive, selection_config, verification, output / "samples")
    report = audit_samples(output / "samples", manifest,
        max_rows_per_file=config["max_rows_per_file"], max_seconds=config["max_total_seconds"], progress=progress)
    report.update({"coverage_evidence_sha256": evidence_hashes, "prior_inspected_members": len(excluded),
                   "new_members_inspected": len(selected), "outer_zip_compressed_bytes": outer_compressed_bytes,
                   "new_npz_container_bytes": manifest["sample_bytes"],
                   "whole_archive_sha256_recomputed": False, "whole_archive_rows_verified": False})
    return report
