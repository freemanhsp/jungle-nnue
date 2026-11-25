"""参考同步工具的本地 Git 集成测试，不访问外部网络。"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


PROJECT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("git"), "Git is required")
class ReferenceSyncTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="jungle reference tests ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.project = self.root / "workspace with spaces" / "renamed-project"
        (self.project / "scripts").mkdir(parents=True)
        shutil.copyfile(PROJECT / "scripts/sync_references.py", self.project / "scripts/sync_references.py")
        self.upstream = self.root / "upstream"
        self.upstream.mkdir()
        self.git("init", "-b", "main")
        contents = {
            "README.md": b"Reference implementation\n",
            "LICENSE": b"Test fixture license\n",
            "src/eval.py": b"# original evaluation\r\n",
            "src/data/loader.py": b"# source package named data\n",
            "tests/fixtures/sample.txt": b"small test fixture\n",
            "models/model.pt": b"excluded weight",
            "data/train.jsonl": b"excluded training data",
            "build/generated.o": b"excluded build output",
        }
        for name, content in contents.items():
            path = self.upstream / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        self.git("add", ".")
        self.git("commit", "-m", "Initial reference fixture")
        first = self.git("rev-parse", "HEAD")
        link = self.git("hash-object", "-w", "--stdin", input_data="src/eval.py")
        self.git("update-index", "--add", "--cacheinfo", f"120000,{link},eval-link")
        self.git("update-index", "--add", "--cacheinfo", f"160000,{first},dependency")
        self.git("commit", "-m", "Add link and submodule references")
        self.commit = self.git("rev-parse", "HEAD")
        policy = json.loads((PROJECT / "docs/references/manifest.json").read_text())["reference_sync"]
        self.manifest = {
            "schema_version": 1, "path_base": "main_repository_root",
            "documents": [], "reference_sync": policy,
            "repositories": [{
                "id": "fixture", "source_url": self.upstream.as_uri(),
                "local_path": "reference-sources/fixture",
                "commit": None, "ref": None, "enabled": True,
                "status": "not_downloaded", "license_status": "not_reviewed",
            }],
        }
        self.manifest_path = self.project / "docs/references/manifest.json"
        self.write_manifest()
        self.cache = self.project.parent / "references/repos/fixture"
        self.snapshot = self.project / "reference-sources/fixture"

    def git(self, *arguments, input_data=None):
        result = subprocess.run(
            ["git", "-c", "user.name=Reference tests",
             "-c", "user.email=reference-tests@example.invalid",
             "-c", "commit.gpgsign=false", "-c", f"core.hooksPath={os.devnull}",
             "-c", "core.autocrlf=false", *arguments],
            cwd=self.upstream, input=input_data, capture_output=True, text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def write_manifest(self):
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2) + "\n")

    def run_script(self, *arguments, expected=0):
        result = subprocess.run(
            [sys.executable, "-B", str(self.project / "scripts/sync_references.py"), *arguments],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def record(self):
        return json.loads(self.manifest_path.read_text())["repositories"][0]

    def metadata(self):
        return json.loads((self.snapshot / ".reference-provenance.json").read_text())

    def change_upstream(self):
        (self.upstream / "src/eval.py").write_bytes(b"# updated evaluation\n")
        self.git("add", "src/eval.py")
        self.git("commit", "-m", "Update reference")
        return self.git("rev-parse", "HEAD")

    def test_sync_exports_fixed_commit_without_git_or_large_artifacts(self):
        self.run_script()
        self.assertTrue((self.cache / ".git").is_dir())
        self.assertFalse((self.snapshot / ".git").exists())
        self.assertEqual((self.snapshot / "src/eval.py").read_bytes(), b"# original evaluation\r\n")
        self.assertTrue((self.snapshot / "src/data/loader.py").is_file())
        self.assertTrue((self.snapshot / "tests/fixtures/sample.txt").is_file())
        for directory in ("models", "data", "build"):
            self.assertFalse((self.snapshot / directory).exists())
        metadata = self.metadata()
        self.assertEqual(metadata["commit"], self.commit)
        self.assertEqual(metadata["symlinks_as_text"]["eval-link"], "src/eval.py")
        self.assertFalse((self.snapshot / "eval-link").is_symlink())
        self.assertTrue(any(item["path"] == "dependency" and item["reason"].startswith("commit:") for item in metadata["excluded"]))
        for name, checksum in metadata["files"].items():
            self.assertEqual(hashlib.sha256((self.snapshot / name).read_bytes()).hexdigest(), checksum)
        self.assertEqual(self.record()["status"], "imported")
        self.assertEqual(self.record()["license_status"], "not_reviewed")
        self.assertIn("LICENSE", self.record()["snapshot"]["license_files"])

    def test_repeated_sync_keeps_pin_and_explicit_update_changes_it(self):
        self.run_script()
        manifest_before = self.manifest_path.read_bytes()
        metadata_before = (self.snapshot / ".reference-provenance.json").read_bytes()
        updated = self.change_upstream()
        self.run_script()
        self.assertEqual(self.manifest_path.read_bytes(), manifest_before)
        self.assertEqual((self.snapshot / ".reference-provenance.json").read_bytes(), metadata_before)
        self.run_script("--update")
        self.assertEqual(self.record()["commit"], updated)
        self.assertEqual((self.snapshot / "src/eval.py").read_bytes(), b"# updated evaluation\n")
        self.assertFalse(list(self.snapshot.parent.glob(".*-stage-*")))
        self.assertFalse(list(self.snapshot.parent.glob(".*-backup-*")))

    def test_fetch_then_import_works_without_upstream_access(self):
        self.run_script("fetch")
        self.assertTrue(self.cache.exists())
        self.assertFalse(self.snapshot.exists())
        self.assertEqual(self.record()["status"], "downloaded")
        self.upstream.rename(self.root / "upstream-unavailable")
        self.run_script("import")
        self.assertEqual(self.record()["status"], "imported")

    def test_snapshot_local_edits_are_preserved_before_fetch(self):
        self.run_script()
        sentinel = b"my local source edits\n"
        (self.snapshot / "src/eval.py").write_bytes(sentinel)
        self.change_upstream()
        result = self.run_script("--update", expected=1)
        self.assertIn("Snapshot has local changes", result.stdout)
        self.assertEqual((self.snapshot / "src/eval.py").read_bytes(), sentinel)
        self.assertEqual(self.record()["commit"], self.commit)

    def test_cache_local_edits_are_preserved(self):
        self.run_script()
        sentinel = b"my local cache edits\n"
        (self.cache / "README.md").write_bytes(sentinel)
        self.change_upstream()
        result = self.run_script("--update", expected=1)
        self.assertIn("Cache has local changes", result.stdout)
        self.assertEqual((self.cache / "README.md").read_bytes(), sentinel)
        self.assertEqual(self.record()["commit"], self.commit)

    def test_dry_run_and_available_snapshot_do_not_download(self):
        before = self.manifest_path.read_bytes()
        self.run_script("--dry-run")
        self.assertEqual(self.manifest_path.read_bytes(), before)
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.snapshot.exists())
        self.run_script()
        self.cache.rename(self.root / "cache-on-other-device")
        self.upstream.rename(self.root / "upstream-unavailable")
        result = self.run_script()
        self.assertIn("no cache download needed", result.stdout)
        self.assertFalse(self.cache.exists())
        self.run_script("status")

    def test_new_cache_recovers_a_pinned_commit_from_shallow_clone(self):
        self.run_script()
        self.cache.rename(self.root / "cache-on-other-device")
        updated = self.change_upstream()
        self.assertNotEqual(updated, self.commit)
        self.run_script("fetch")
        self.assertEqual(self.record()["commit"], self.commit)
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.cache, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), self.commit)

    def test_unknown_ids_and_unmanaged_snapshot_are_rejected(self):
        self.run_script("--only", "unknown", expected=1)
        self.assertFalse(self.cache.exists())
        self.snapshot.mkdir(parents=True)
        sentinel = self.snapshot / "README.md"
        sentinel.write_text("manual download to preserve\n")
        result = self.run_script(expected=1)
        self.assertIn("not a managed snapshot", result.stdout)
        self.assertFalse(self.cache.exists())
        self.assertEqual(sentinel.read_text(), "manual download to preserve\n")

    def test_size_limit_failure_leaves_no_partial_snapshot(self):
        self.manifest["reference_sync"]["max_file_bytes"] = 1
        self.write_manifest()
        result = self.run_script(expected=1)
        self.assertIn("configured snapshot limit", result.stdout)
        self.assertFalse(self.snapshot.exists())
        self.assertEqual(self.record()["status"], "downloaded")

    def test_batch_continues_after_one_repository_fails(self):
        bad = dict(self.manifest["repositories"][0])
        bad.update(id="missing", source_url=str(self.root / "missing-upstream"), local_path="reference-sources/missing")
        self.manifest["repositories"].insert(0, bad)
        self.write_manifest()
        self.run_script(expected=1)
        self.assertTrue((self.snapshot / "LICENSE").exists())
        self.assertFalse((self.cache.parent / "missing").exists())
        self.assertFalse(list(self.cache.parent.glob(".missing-clone-*")))
        records = json.loads(self.manifest_path.read_text())["repositories"]
        self.assertEqual(records[0]["status"], "not_downloaded")
        self.assertEqual(records[1]["status"], "imported")


if __name__ == "__main__":
    unittest.main()
