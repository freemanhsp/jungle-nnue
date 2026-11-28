#!/usr/bin/env python3
"""Import a verified GitHub source ZIP as an initial offline reference snapshot."""

import argparse
import fnmatch
import hashlib
import json
import re
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from sync_references import (
    PROVENANCE, ReferenceError, check_snapshot, inventory,
    remove_generated_tree, save_manifest, snapshot_settings,
)


def import_archive(entry, version, archive, target, policy):
    settings = snapshot_settings(entry, policy)
    commit = version["commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ReferenceError("A complete verified Git commit is required")
    if entry["commit"] != commit or entry["source_url"] != version["source_url"]:
        raise ReferenceError("Version record differs from manifest")
    with archive.open("rb") as source:
        checksum = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    if checksum.hexdigest() != version["archive_sha256"]:
        raise ReferenceError("Archive SHA256 differs from verified version record")
    root = version["archive_root"]
    short = root.rsplit("-", 1)[-1]
    if not re.fullmatch(r"[0-9a-f]{7,40}", short) or not commit.startswith(short):
        raise ReferenceError("Archive root does not match commit")
    previous = check_snapshot(target)
    if previous:
        if (previous.get("commit") == commit and previous.get("source_url") == entry["source_url"]
                and previous.get("policy") == settings):
            return previous
        raise ReferenceError("Existing snapshot preserved; archive import only initializes missing snapshots")
    if target.parent.is_symlink():
        raise ReferenceError("Snapshot parent cannot be a symlink")
    included, excluded, names, total = [], [], {}, 0
    with zipfile.ZipFile(archive) as source:
        for info in source.infolist():
            path = PurePosixPath(info.filename)
            if (path.is_absolute() or ".." in path.parts or "\\" in info.filename
                    or ":" in info.filename or not path.parts or path.parts[0] != root
                    or any(p in (".git", PROVENANCE) for p in path.parts)):
                raise ReferenceError(f"Unsupported archive path: {info.filename}")
            if len(path.parts) == 1 or info.is_dir():
                continue
            name = PurePosixPath(*path.parts[1:]).as_posix()
            for length in range(1, len(path.parts)):
                prefix = PurePosixPath(*path.parts[1:1+length]).as_posix()
                folded = prefix.casefold()
                if folded in names and names[folded] != prefix:
                    raise ReferenceError(f"Case-colliding archive path: {name}")
                names[folded] = prefix
            if any(item[0] == name for item in included):
                raise ReferenceError(f"Duplicate archive path: {name}")
            pattern = next((p for p in settings["exclude_patterns"] if fnmatch.fnmatchcase(name, p)), None)
            if pattern:
                excluded.append({"path": name, "reason": pattern})
                continue
            if info.file_size > settings["max_file_bytes"]:
                raise ReferenceError(f"File exceeds configured limit: {name}")
            total += info.file_size
            if total > settings["max_snapshot_bytes"]:
                raise ReferenceError("Snapshot exceeds configured size limit")
            included.append((name, info))
        if not included:
            raise ReferenceError("No source files left after exclusions")
        target.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{entry['id']}-archive-", dir=target.parent))
        try:
            modes, links = {}, {}
            for name, info in included:
                content = source.read(info)  # ZIP CRC verified by zipfile before publishing.
                destination = stage.joinpath(*PurePosixPath(name).parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
                archive_mode = info.external_attr >> 16
                mode = "120000" if stat.S_ISLNK(archive_mode) else "100755" if archive_mode & 0o111 else "100644"
                modes[name] = mode
                if mode == "100755":
                    destination.chmod(0o755)
                elif mode == "120000":
                    links[name] = content.decode("utf-8", errors="replace")
            files = inventory(stage)
            checksum = hashlib.sha256(json.dumps(files, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            metadata = {
                "schema_version": 1, "source_url": entry["source_url"], "commit": commit,
                "policy": settings, "files": files, "file_modes": modes, "bytes": total,
                "sha256": checksum, "excluded": excluded, "symlinks_as_text": links,
                "license_files": [p for p in files if PurePosixPath(p).name.lower().startswith(("license", "copying", "notice"))],
                "archive": {"sha256": version["archive_sha256"], "root": root,
                            "commit_resolution": "GitHub commits API; recorded in resource inventory"},
            }
            (stage / PROVENANCE).write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")
            if target.exists():
                raise ReferenceError("Target appeared during import; preserved")
            stage.rename(target)
            return metadata
        finally:
            if stage.exists():
                remove_generated_tree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--versions", required=True, type=Path, help="Verified source-versions.json")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    manifest_path = project / "docs/references/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next(r for r in manifest["repositories"] if r["id"] == args.id)
    version = next(r for r in json.loads(args.versions.read_text(encoding="utf-8")) if r["id"] == args.id)
    path = PurePosixPath(entry["local_path"])
    if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("reference-sources",):
        raise ReferenceError("Snapshot path must be inside reference-sources")
    metadata = import_archive(entry, version, args.archive, project.joinpath(*path.parts), manifest["reference_sync"])
    entry["status"] = "imported"
    entry["downloaded_commit"] = metadata["commit"]
    entry["snapshot"] = {"commit": metadata["commit"], "files": len(metadata["files"]),
                         "bytes": metadata["bytes"], "sha256": metadata["sha256"],
                         "provenance_path": f"{entry['local_path']}/{PROVENANCE}",
                         "license_files": metadata["license_files"]}
    save_manifest(manifest_path, manifest)
    print(f"{entry['id']}: {len(metadata['files'])} files, {metadata['bytes']} bytes, {metadata['commit']}")


if __name__ == "__main__":
    try:
        main()
    except (ReferenceError, OSError, ValueError, KeyError, StopIteration, zipfile.BadZipFile) as error:
        raise SystemExit(f"Archive import failed: {error}")
