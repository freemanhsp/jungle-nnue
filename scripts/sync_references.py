"""克隆/更新外层参考仓库，并将固定版本源码导入内层快照。"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import tempfile


PROVENANCE = ".reference-provenance.json"


class ReferenceError(Exception):
    pass


def remove_generated_tree(directory: Path) -> None:
    def retry(function, path, error):
        if not isinstance(error[1], PermissionError):
            raise error[1]
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        function(path)

    shutil.rmtree(directory, onerror=retry)


def git(arguments, *, cwd: Path, timeout: int, binary=False, input_data=None):
    environment = os.environ.copy()
    environment.update(GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
    command = [
        "git", "--no-replace-objects", "-c", f"core.hooksPath={os.devnull}",
        "-c", "core.autocrlf=false", "-c", "core.fsmonitor=false",
        "-c", "submodule.recurse=false", *arguments,
    ]
    try:
        result = subprocess.run(
            command, cwd=cwd, env=environment, input=input_data,
            capture_output=True, text=not binary, timeout=timeout,
            encoding=None if binary else "utf-8", errors=None if binary else "replace",
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ReferenceError(f"Git command failed: {error}") from error
    if result.returncode:
        message = result.stderr
        if binary:
            message = message.decode("utf-8", errors="replace")
        raise ReferenceError(message.strip() or "Git command failed")
    return result.stdout if binary else result.stdout.strip()


def normalized_source(value: str) -> str:
    return value.rstrip("/").removesuffix(".git")


def resolve_commit(cache: Path, revision: str, timeout: int) -> str:
    commit = git(["rev-parse", "--verify", f"{revision}^{{commit}}"], cwd=cache, timeout=timeout)
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        raise ReferenceError(f"Invalid commit: {commit}")
    return commit


def check_cache(cache: Path, source: str, timeout: int) -> None:
    if cache.is_symlink() or not (cache / ".git").is_dir():
        raise ReferenceError(f"Expected a regular Git clone: {cache}")
    top = git(["rev-parse", "--show-toplevel"], cwd=cache, timeout=timeout)
    if Path(top).resolve() != cache.resolve():
        raise ReferenceError(f"Unexpected Git root: {cache}")
    origin = git(["remote", "get-url", "origin"], cwd=cache, timeout=timeout)
    if normalized_source(origin) != normalized_source(source):
        raise ReferenceError(f"Origin differs from manifest: {cache}")
    if git(["status", "--porcelain", "--untracked-files=all"], cwd=cache, timeout=timeout):
        raise ReferenceError(f"Cache has local changes; preserved: {cache}")


def fetch_reference(entry, cache: Path, *, update: bool, timeout: int) -> str:
    source = entry["source_url"]
    if not isinstance(source, str) or not source or source.startswith("-") or "\n" in source:
        raise ReferenceError("Invalid source_url")
    ref = entry.get("ref")
    if ref is not None and (not isinstance(ref, str) or not ref or ref.startswith("-") or "\n" in ref):
        raise ReferenceError("ref must be a branch/tag name or null")
    pinned = entry.get("commit")
    if pinned is not None and not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", pinned):
        raise ReferenceError("commit must be a full commit SHA or null")
    if cache.is_symlink():
        raise ReferenceError(f"Cache cannot be a symlink: {cache}")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{entry['id']}-clone-", dir=cache.parent))
        try:
            arguments = ["clone", "--depth=1", "--single-branch", "--no-tags", "--no-recurse-submodules"]
            if ref:
                arguments.append(f"--branch={ref}")
            git([*arguments, "--", source, str(temporary)], cwd=cache.parent, timeout=timeout)
            check_cache(temporary, source, timeout)
            temporary.rename(cache)
        finally:
            if temporary.exists():
                remove_generated_tree(temporary)
    check_cache(cache, source, timeout)
    if update:
        git(["fetch", "--depth=1", "--no-tags", "origin", ref or "HEAD"], cwd=cache, timeout=timeout)
        commit = resolve_commit(cache, "FETCH_HEAD", timeout)
    elif pinned:
        try:
            commit = resolve_commit(cache, pinned, timeout)
        except ReferenceError:
            git(["fetch", "--depth=1", "--no-tags", "origin", pinned], cwd=cache, timeout=timeout)
            commit = resolve_commit(cache, pinned, timeout)
    else:
        commit = resolve_commit(cache, "HEAD", timeout)
    if resolve_commit(cache, "HEAD", timeout) != commit:
        git(["checkout", "--detach", commit], cwd=cache, timeout=timeout)
    return commit


def inventory(directory: Path):
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ReferenceError(f"Snapshot contains a symlink; preserved: {path}")
        if path.is_file() and path.relative_to(directory).as_posix() != PROVENANCE:
            files[path.relative_to(directory).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def check_snapshot(target: Path):
    if target.is_symlink():
        raise ReferenceError(f"Snapshot cannot be a symlink: {target}")
    if not target.exists():
        return None
    metadata = target / PROVENANCE
    if not target.is_dir() or not metadata.is_file() or metadata.is_symlink():
        raise ReferenceError(f"Existing directory is not a managed snapshot; preserved: {target}")
    record = json.loads(metadata.read_text(encoding="utf-8"))
    if record.get("files") != inventory(target):
        raise ReferenceError(f"Snapshot has local changes; preserved: {target}")
    return record


def snapshot_settings(entry, policy):
    return {
        "exclude_patterns": entry.get("exclude_patterns", policy["exclude_patterns"]),
        "max_file_bytes": policy["max_file_bytes"],
        "max_snapshot_bytes": policy["max_snapshot_bytes"],
    }


def export_snapshot(entry, cache: Path, target: Path, commit: str, policy, timeout: int):
    previous = check_snapshot(target)
    settings = snapshot_settings(entry, policy)
    if previous and previous.get("commit") == commit and previous.get("policy") == settings and previous.get("source_url") == entry["source_url"]:
        print(f"  snapshot unchanged: {target}")
        return previous
    tree = git(["ls-tree", "-r", "-z", "-l", "--full-tree", commit], cwd=cache, timeout=timeout, binary=True)
    included, excluded = [], []
    total = 0
    names = {}
    for record in tree.split(b"\0"):
        if not record:
            continue
        header, encoded_path = record.split(b"\t", 1)
        mode, kind, object_id, size = header.decode("ascii").split()
        name = encoded_path.decode("utf-8")
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or any(part == PROVENANCE for part in path.parts):
            raise ReferenceError(f"Unsupported source path: {name}")
        if kind != "blob":
            excluded.append({"path": name, "reason": f"{kind}: {object_id}"})
            continue
        pattern = next((p for p in settings["exclude_patterns"] if fnmatch.fnmatchcase(name, p)), None)
        if pattern:
            excluded.append({"path": name, "reason": pattern})
            continue
        for length in range(1, len(path.parts) + 1):
            prefix = PurePosixPath(*path.parts[:length]).as_posix()
            if prefix.casefold() in names and names[prefix.casefold()] != prefix:
                raise ReferenceError(f"Case-colliding source path: {name}")
            names[prefix.casefold()] = prefix
        size = int(size)
        if size > settings["max_file_bytes"]:
            raise ReferenceError(f"File exceeds configured snapshot limit: {name} ({size} bytes)")
        total += size
        included.append((name, object_id, size, mode))
    if total > settings["max_snapshot_bytes"]:
        raise ReferenceError(f"Snapshot exceeds configured size limit: {total} bytes")
    if not included:
        raise ReferenceError("No source files left after exclusions")

    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{entry['id']}-stage-", dir=target.parent))
    backup = None
    try:
        requests = ("\n".join(item[1] for item in included) + "\n").encode("ascii")
        blobs = io.BytesIO(git(["cat-file", "--batch"], cwd=cache, timeout=timeout, binary=True, input_data=requests))
        links, modes = {}, {}
        for name, object_id, size, mode in included:
            header = blobs.readline().decode("ascii").split()
            if header != [object_id, "blob", str(size)]:
                raise ReferenceError(f"Unexpected Git object header: {name}")
            content = blobs.read(size)
            if len(content) != size or blobs.read(1) != b"\n":
                raise ReferenceError(f"Incomplete Git object: {name}")
            destination = stage.joinpath(*PurePosixPath(name).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
            modes[name] = mode
            if mode == "100755":
                destination.chmod(0o755)
            elif mode == "120000":
                links[name] = content.decode("utf-8", errors="replace")
        files = inventory(stage)
        checksum = hashlib.sha256(json.dumps(files, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        licenses = [name for name in files if PurePosixPath(name).name.lower().startswith(("license", "copying", "notice"))]
        metadata = {
            "schema_version": 1, "source_url": entry["source_url"], "commit": commit,
            "policy": settings, "files": files, "file_modes": modes,
            "bytes": total, "sha256": checksum, "excluded": excluded,
            "symlinks_as_text": links, "license_files": licenses,
        }
        (stage / PROVENANCE).write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        if target.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".{entry['id']}-backup-", dir=target.parent))
            backup.rmdir()
            target.rename(backup)
        try:
            stage.rename(target)
        except OSError:
            if backup:
                backup.rename(target)
                backup = None
            raise
        if backup:
            remove_generated_tree(backup)
        print(f"  imported {len(files)} files, {total} bytes, {len(excluded)} exclusions")
        if links:
            print(f"  {len(links)} symlinks saved as target text for portability")
        return metadata
    finally:
        if stage.exists():
            remove_generated_tree(stage)


def save_manifest(path: Path, manifest) -> None:
    content = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if path.read_text(encoding="utf-8") == content:
        return
    descriptor, name = tempfile.mkstemp(prefix=".reference-manifest-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(content)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="sync", choices=["sync", "fetch", "import", "status"])
    parser.add_argument("--only", nargs="+", metavar="ID", help="Select specific manifest repositories")
    parser.add_argument("--update", action="store_true", help="Fetch the current branch/tag instead of retaining the pinned commit")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan without network or filesystem writes")
    parser.add_argument("--timeout", type=int, default=300, help="Per Git command timeout in seconds")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.update and args.action not in {"sync", "fetch"}:
        parser.error("--update applies to sync or fetch")
    project = Path(__file__).resolve().parents[1]
    manifest_path = project / "docs/references/manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1 or manifest.get("path_base") != "main_repository_root":
            raise ReferenceError("Unsupported reference manifest format")
        policy = manifest["reference_sync"]
        if not isinstance(policy.get("cache_root"), str) or not policy["cache_root"]:
            raise ReferenceError("reference_sync.cache_root must be a path string")
        for limit in ("max_file_bytes", "max_snapshot_bytes"):
            if type(policy.get(limit)) is not int or policy[limit] <= 0:
                raise ReferenceError(f"reference_sync.{limit} must be a positive integer")
        patterns = policy.get("exclude_patterns")
        if not isinstance(patterns, list) or not all(isinstance(pattern, str) for pattern in patterns):
            raise ReferenceError("exclude_patterns must be a list of strings")
        available = {entry["id"]: entry for entry in manifest["repositories"]}
        if len(available) != len(manifest["repositories"]):
            raise ReferenceError("Duplicate repository ids in manifest")
        if args.only and set(args.only) - available.keys():
            raise ReferenceError(f"Unknown repository ids: {sorted(set(args.only) - available.keys())}")
        selected = [entry for entry in available.values() if entry["id"] in args.only] if args.only else [entry for entry in available.values() if entry.get("enabled", True)]
        if not selected:
            raise ReferenceError("No repositories selected")
        errors = 0
        for entry in selected:
            try:
                identifier = entry["id"]
                if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", identifier):
                    raise ReferenceError(f"Invalid repository id: {identifier}")
                if entry["local_path"] != f"reference-sources/{identifier}":
                    raise ReferenceError("Snapshot path must be reference-sources/<id>")
                target = project / entry["local_path"]
                if entry.get("exclude_patterns") is not None and (not isinstance(entry["exclude_patterns"], list) or not all(isinstance(pattern, str) for pattern in entry["exclude_patterns"])):
                    raise ReferenceError("Repository exclude_patterns must be a list of strings")
                cache = Path(os.path.abspath(project / policy["cache_root"] / identifier))
                if cache.parent.is_symlink() or target.parent.is_symlink():
                    raise ReferenceError("Cache and snapshot parent directories cannot be symlinks")
                print(f"[{identifier}] {args.action}; pin={entry.get('commit') or 'first available version'}", flush=True)
                if args.action == "status":
                    previous = check_snapshot(target)
                    print(f"  cache: {'present' if cache.exists() else 'missing'}")
                    print(f"  snapshot: {previous['commit'] if previous else 'missing'}")
                    continue
                if args.dry_run:
                    print(f"  cache: {cache}")
                    print(f"  snapshot: {target}")
                    print(f"  source: {entry['source_url']}; ref={entry.get('ref') or 'remote HEAD'}; update={args.update}")
                    continue
                if args.action in {"sync", "import"}:
                    check_snapshot(target)
                if args.action == "sync" and not args.update and not cache.exists():
                    previous = check_snapshot(target)
                    if previous and previous.get("commit") == entry.get("commit") and previous.get("source_url") == entry["source_url"] and previous.get("policy") == snapshot_settings(entry, policy):
                        print("  pinned snapshot already available; no cache download needed")
                        continue
                if args.action == "import":
                    check_cache(cache, entry["source_url"], args.timeout)
                    commit = resolve_commit(cache, entry.get("commit") or "HEAD", args.timeout)
                else:
                    commit = fetch_reference(entry, cache, update=args.update, timeout=args.timeout)
                    entry["commit"] = commit
                    entry["downloaded_commit"] = commit
                    if entry.get("snapshot", {}).get("commit") != commit:
                        entry["status"] = "downloaded"
                if args.action in {"sync", "import"}:
                    metadata = export_snapshot(entry, cache, target, commit, policy, args.timeout)
                    entry["commit"] = commit
                    entry["status"] = "imported"
                    entry["snapshot"] = {
                        "commit": commit, "files": len(metadata["files"]),
                        "bytes": metadata["bytes"], "sha256": metadata["sha256"],
                        "provenance_path": f"{entry['local_path']}/{PROVENANCE}",
                        "license_files": metadata["license_files"],
                    }
            except (OSError, UnicodeError, ValueError, KeyError, ReferenceError) as error:
                errors += 1
                print(f"  ERROR: {error}", flush=True)
            finally:
                if args.action != "status" and not args.dry_run:
                    save_manifest(manifest_path, manifest)
        return 1 if errors else 0
    except (OSError, ValueError, KeyError, ReferenceError) as error:
        parser.exit(1, f"Reference synchronization failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
