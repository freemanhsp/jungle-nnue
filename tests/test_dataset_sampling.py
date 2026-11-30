"""Bounded ZIP member selection; tiny local payloads, no research archive."""

import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile

from jungle_nnue.data.sampling import sample_archive


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.archive = self.root / "archive.zip"
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr("b10c384n_sgd-s20-d1/tdata/b.npz", b"second")
            archive.writestr("b10c384n_sgd-s10-d1/tdata/z.npz", b"not-selected")
            archive.writestr("b10c384n_sgd-s10-d1/tdata/a.npz", b"first")
            archive.writestr("../../escape", b"not-extracted")
        digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        self.config = {"schema_version": 1, "dataset_id": "fixture", "archive_bytes": self.archive.stat().st_size,
                       "source_revision": "fixture-revision", "archive_sha256_from_prior_verification": digest,
                       "training_steps": [10, 20], "files_per_period": 1, "max_member_bytes": 64}
        self.verification = {"bytes": self.archive.stat().st_size, "sha256": digest,
                             "requested_revision": "fixture-revision", "matched_pinned_sha256": True}

    def test_selects_periods_and_names_without_archive_order_or_unrelated_paths(self):
        output = self.root / "samples"
        report = sample_archive(self.archive, self.config, self.verification, output)
        self.assertEqual([r["path"] for r in report["members"]], ["npz/a.npz", "npz/b.npz"])
        self.assertEqual((output / "npz/a.npz").read_bytes(), b"first")
        self.assertEqual(report["sample_bytes"], 11)
        self.assertFalse(report["whole_archive_sha256_recomputed"])

    def test_prior_verification_and_existing_output_are_not_silently_overridden(self):
        bad = dict(self.verification, requested_revision="wrong")
        with self.assertRaisesRegex(ValueError, "verification differs"):
            sample_archive(self.archive, self.config, bad, self.root / "samples")
        output = self.root / "samples"
        output.mkdir()
        (output / "user.txt").write_text("keep")
        with self.assertRaisesRegex(ValueError, "already exists"):
            sample_archive(self.archive, self.config, self.verification, output)
        self.assertEqual((output / "user.txt").read_text(), "keep")

    def test_missing_period_or_oversized_member_leaves_no_completed_output(self):
        for config in (dict(self.config, training_steps=[30]), dict(self.config, max_member_bytes=2)):
            output = self.root / "samples"
            with self.subTest(config=config), self.assertRaises(ValueError):
                sample_archive(self.archive, config, self.verification, output)
            self.assertFalse(output.exists())

    def test_excludes_previous_members_and_enforces_explicit_selection(self):
        names = ['b10c384n_sgd-s10-d1/tdata/z.npz', 'b10c384n_sgd-s20-d1/tdata/b.npz']
        config = dict(self.config, excluded_archive_members=['b10c384n_sgd-s10-d1/tdata/a.npz'],
                      selected_archive_members=names)
        result = sample_archive(self.archive, config, self.verification, self.root / 'new')
        self.assertEqual([m['archive_member'] for m in result['members']], names)
        with self.assertRaisesRegex(ValueError, 'frozen explicit'):
            sample_archive(self.archive, dict(config, selected_archive_members=names[::-1]),
                           self.verification, self.root / 'bad')
        self.assertFalse((self.root / 'bad').exists())


if __name__ == "__main__":
    unittest.main()
