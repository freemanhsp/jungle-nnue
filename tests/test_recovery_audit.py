"""Small hand-built observations; no real archive, teacher or training."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jungle_nnue.data.katago_v201 import decode_row
from jungle_nnue.data.recovery_audit import audit_samples, classify, prior_members, sha256
from v201_fixtures import raw_row, write_npz


def row(*, other_rule=False, side=False, stage=0, duplicate=False, mirror=False, game=1):
    extra = {}
    if mirror:
        extra = {6: [(5, 7)], 13: [(1, 1)]}
    if duplicate:
        extra = {6: [(1, 7), (2, 7)]}
    if stage:
        extra[38] = [(1, 7)]
    raw = raw_row(extra)
    g, t = list(raw.globals), list(raw.targets)
    g[28], g[0], g[6] = 1, stage, int(other_rule)
    t[33], t[41] = int(not side), game
    return replace(raw, globals=tuple(g), targets=tuple(t))


class RecoveryAuditTests(unittest.TestCase):
    def test_disjoint_tiers_keep_endgames_and_do_not_reuse_side_labels(self):
        cases = [(row(), "old_candidates"), (row(side=True), "same_rules_extra_stage0"),
                 (row(other_rule=True), "other_rules_stage0"), (row(stage=1), "stage1"),
                 (row(duplicate=True), None)]
        for raw, expected in cases:
            self.assertEqual(classify(decode_row(raw)), expected)
        # Only two animals remain, but this is still standard inventory.
        self.assertEqual(sum(p != 0 for p in decode_row(row()).board), 2)

    def test_cross_rule_mirror_and_stage_dedup_are_board_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "sample.npz"
            rows = [row(), row(mirror=True, game=2), row(other_rule=True, game=3),
                    row(side=True), row(stage=1), row(duplicate=True)]
            write_npz(path, rows)
            manifest = {"members": [{"path": path.name, "archive_member": "source/sample.npz",
                                      "sha256": sha256(path)}]}
            result = audit_samples(root, manifest)
            self.assertEqual(result["totals"]["checked_rows"], 6)
            self.assertEqual(result["totals"]["old_candidates"], 2)
            self.assertEqual(result["totals"]["inventory_compatible_rows"], 5)
            self.assertEqual(result["cohorts"]["all_inventory"]["grouping"]["board_reflection_families"], 1)
            self.assertEqual(result["cohorts"]["all_inventory"]["grouping"]["unique_games"], 3)
            self.assertEqual(result["cohorts"]["all_inventory"]["grouping"]["connected_components"], 1)
            self.assertEqual(result["stage1_board_family_overlap"], {"with_stage0": 1, "only_stage1": 0})
            self.assertIsNone(result["complete_target_states_verified"])
            self.assertIsNone(result["train_eligible_new_rows_verified"])
            self.assertTrue(result["files"][0]["numeric_arrays_crc_checked"])
            with self.assertRaisesRegex(ValueError, "sample bytes changed"):
                path.write_bytes(path.read_bytes() + b"changed")
                audit_samples(root, manifest)

    def test_changed_coverage_metadata_is_rejected_without_raw_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved = root / "saved.json"
            saved.write_text(json.dumps({"members": [{"archive_member": "old.npz"}]}))
            recap = {"source_batches": [{"evidence": "saved.json"}],
                     "evidence_sha256": {"saved.json": sha256(saved)}}
            (root / "recap.json").write_text(json.dumps(recap))
            saved.write_text("{}")
            with self.assertRaisesRegex(ValueError, "coverage evidence changed"):
                prior_members(root, "recap.json")

    def test_budget_expiry_never_reports_partial_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "sample.npz"
            write_npz(path, [row()])
            manifest = {"members": [{"path": path.name, "sha256": sha256(path)}]}
            with patch("jungle_nnue.data.recovery_audit.time.monotonic", side_effect=[0, 181]):
                with self.assertRaises(TimeoutError):
                    audit_samples(root, manifest)


if __name__ == "__main__":
    unittest.main()
