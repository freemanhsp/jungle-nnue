"""Offline ZIP import checks: provenance, hostile paths and existing edits."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from import_reference_archive import import_archive
from sync_references import ReferenceError, check_snapshot


class ArchiveImportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="reference zip ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = self.root / "source.zip"
        self.target = self.root / "reference-sources" / "fixture"
        self.commit = "abcdef0" + "1" * 33
        self.prefix = "owner-repo-abcdef0"
        self.entry = {"id": "fixture", "source_url": "https://github.com/owner/repo", "commit": self.commit}
        self.policy = {"exclude_patterns": ["*.pt"], "max_file_bytes": 1024, "max_snapshot_bytes": 4096}

    def fixture(self, files):
        with zipfile.ZipFile(self.archive, "w") as archive:
            for name, content in files.items():
                archive.writestr(self.prefix + "/" + name, content)
        return {"commit": self.commit, "source_url": self.entry["source_url"], "archive_root": self.prefix,
                "archive_sha256": hashlib.sha256(self.archive.read_bytes()).hexdigest()}

    def test_portable_snapshot_and_repeat_preserve_bytes(self):
        version = self.fixture({"src/main.py": b"# source\r\n", "LICENSE": b"fixture", "model.pt": b"excluded"})
        metadata = import_archive(self.entry, version, self.archive, self.target, self.policy)
        self.assertEqual((self.target / "src/main.py").read_bytes(), b"# source\r\n")
        self.assertFalse((self.target / "model.pt").exists())
        self.assertEqual(check_snapshot(self.target), metadata)
        self.assertEqual(import_archive(self.entry, version, self.archive, self.target, self.policy), metadata)

    def test_archive_checksum_and_version_mismatch_publish_nothing(self):
        version = self.fixture({"README.md": b"source"})
        self.archive.write_bytes(self.archive.read_bytes() + b"changed")
        with self.assertRaisesRegex(ReferenceError, "SHA256"):
            import_archive(self.entry, version, self.archive, self.target, self.policy)
        version = self.fixture({"README.md": b"source"})
        version["commit"] = "2" * 40
        with self.assertRaisesRegex(ReferenceError, "manifest"):
            import_archive(self.entry, version, self.archive, self.target, self.policy)
        self.assertFalse(self.target.exists())

    def test_traversal_and_case_collision_publish_nothing(self):
        for files in ({"../escape": b"bad"}, {"src/Readme": b"a", "src/readme": b"b"}):
            with self.subTest(files=files):
                version = self.fixture(files)
                with self.assertRaises(ReferenceError):
                    import_archive(self.entry, version, self.archive, self.target, self.policy)
                self.assertFalse(self.target.exists())
        self.assertFalse((self.root / "escape").exists())

    def test_user_edit_is_preserved(self):
        version = self.fixture({"README.md": b"source"})
        import_archive(self.entry, version, self.archive, self.target, self.policy)
        (self.target / "README.md").write_bytes(b"user edit")
        with self.assertRaisesRegex(ReferenceError, "local changes"):
            import_archive(self.entry, version, self.archive, self.target, self.policy)
        self.assertEqual((self.target / "README.md").read_bytes(), b"user edit")
