"""从主仓库内的模板初始化相邻工作区；保留已有文件。"""

from __future__ import annotations

import argparse
from pathlib import Path


def initialize_workspace(project_root: Path, *, dry_run: bool = False) -> None:
    project_root = project_root.resolve()
    workspace = project_root.parent
    templates = project_root / "scripts" / "workspace-templates"
    if not templates.is_dir():
        raise ValueError(f"Workspace templates not found: {templates}")
    if project_root.name == "references":
        raise ValueError("The project directory cannot be named references.")

    files = []
    for template in sorted(templates.rglob("*.template")):
        relative = template.relative_to(templates)
        target = workspace / relative.with_name(relative.name.removesuffix(".template"))
        content = template.read_text(encoding="utf-8").replace(
            "{{PROJECT_DIR}}", project_root.name
        )
        files.append((target, content))

    # Validate targets before creating files, including parent directory conflicts.
    directories = [workspace / "references" / name for name in ("repos", "documents")]
    for target, _ in files:
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"Expected a regular file or an absent path: {target}")
        directories.append(target.parent)
    for directory in directories:
        for parent in (directory, *directory.parents):
            if parent == workspace.parent:
                break
            if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
                raise ValueError(f"Expected a directory or an absent path: {parent}")

    print(f"Project: {project_root}")
    print(f"Workspace: {workspace}")
    for target, content in files:
        if target.exists():
            matches = target.read_bytes() == content.encode("utf-8")
            state = "unchanged" if matches else "preserved; differs from template"
            print(f"{state}: {target}")
        elif dry_run:
            print(f"would create: {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("x", encoding="utf-8", newline="\n") as output:
                output.write(content)
            print(f"created: {target}")

    for directory in sorted(set(directories)):
        if directory.exists():
            continue
        if dry_run:
            print(f"would create directory: {directory}")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            print(f"created directory: {directory}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Show changes without writing files"
    )
    args = parser.parse_args()
    try:
        initialize_workspace(Path(__file__).resolve().parents[1], dry_run=args.dry_run)
    except (OSError, UnicodeError, ValueError) as error:
        parser.exit(1, f"Workspace initialization failed: {error}\n")


if __name__ == "__main__":
    main()
