"""Extract a deterministic, bounded set of NPZ members without unpacking all data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tempfile
import zipfile


def sample_archive(archive: Path, config: dict, verification: dict, output: Path) -> dict:
    if output.exists():
        raise ValueError("output already exists")
    if config.get("schema_version") != 1:
        raise ValueError("unsupported development configuration")
    if (archive.stat().st_size != config["archive_bytes"]
            or verification.get("bytes") != config["archive_bytes"]
            or verification.get("sha256") != config["archive_sha256_from_prior_verification"]
            or verification.get("requested_revision") != config["source_revision"]
            or verification.get("matched_pinned_sha256") is not True):
        raise ValueError("archive size or prior fixed-revision verification differs")
    steps, count, bound = config["training_steps"], config["files_per_period"], config["max_member_bytes"]
    if (not isinstance(steps, list) or not steps or len(steps) != len(set(steps))
            or any(type(step) is not int or step < 0 for step in steps)
            or type(count) is not int or not 1 <= count <= 32
            or type(bound) is not int or not 0 < bound <= 64 * 2**20):
        raise ValueError("invalid bounded selection parameters")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        available: dict[int, list[zipfile.ZipInfo]] = {step: [] for step in steps}
        for member in source.infolist():
            parts = PurePosixPath(member.filename).parts
            if len(parts) != 3 or parts[1] != "tdata" or not parts[2].endswith(".npz"):
                continue
            match = re.fullmatch(r"b10c384n_sgd-s([0-9]+)-d[0-9]+", parts[0])
            if match and int(match[1]) in available:
                available[int(match[1])].append(member)
        excluded = config.get("excluded_archive_members", [])
        if not isinstance(excluded, list) or len(excluded) != len(set(excluded)):
            raise ValueError("invalid excluded member inventory")
        selected = []
        for step in steps:
            members = sorted((m for m in available[step] if m.filename not in excluded),
                             key=lambda item: item.filename)
            if len(members) < count:
                raise ValueError(f"period {step} has fewer than {count} NPZ members")
            selected.extend((step, member) for member in members[:count])
        if ("selected_archive_members" in config
                and [m.filename for _, m in selected] != config["selected_archive_members"]):
            raise ValueError("selection differs from frozen explicit member list")
        names = [PurePosixPath(member.filename).name for _, member in selected]
        if len(names) != len(set(names)) or any(name in (".", "..") for name in names):
            raise ValueError("selected member filenames are not distinct")
        if any(member.file_size <= 0 or member.file_size > bound for _, member in selected):
            raise ValueError("selected member exceeds configured byte bound")
        records = []
        with tempfile.TemporaryDirectory(prefix=".jungle-samples-", dir=output.parent) as temporary:
            staging = Path(temporary)
            (staging / "npz").mkdir()
            for step, member in selected:
                filename = PurePosixPath(member.filename).name
                digest = hashlib.sha256()
                copied = 0
                with source.open(member) as incoming, (staging / "npz" / filename).open("xb") as outgoing:
                    for block in iter(lambda: incoming.read(2**20), b""):
                        copied += len(block)
                        if copied > bound:
                            raise ValueError("expanded member exceeds byte bound")
                        digest.update(block)
                        outgoing.write(block)
                if copied != member.file_size:
                    raise ValueError("member length mismatch")
                records.append({"training_step": step, "archive_member": member.filename,
                                "path": "npz/" + filename, "bytes": copied,
                                "sha256": digest.hexdigest(), "crc32_checked": True})
            report = {"schema_version": 1, "dataset_id": config["dataset_id"],
                      "source_revision": config["source_revision"],
                      "archive_bytes": archive.stat().st_size,
                      "prior_archive_sha256": config["archive_sha256_from_prior_verification"],
                      "whole_archive_sha256_recomputed": False,
                      "selection": "specified periods, lexicographic first unused NPZ members; no target inspection",
                      "config": config, "members": records,
                      "sample_bytes": sum(record["bytes"] for record in records)}
            (staging / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if output.exists():
                raise ValueError("output appeared during extraction")
            staging.rename(output)
    return report
