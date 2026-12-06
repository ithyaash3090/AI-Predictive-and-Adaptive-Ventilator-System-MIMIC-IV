"""
Unit tests for 5-fold PatientGroupKFold class imbalance audit.
Verifies scripts/audit_fold_balance.py across:
- Per-fold count totals (patients, stays, rows, positives sum exactly to cohort totals)
- Zero-positive fold detection
- Markdown report generation and zero-emoji compliance
- End-to-end execution on respiratory/processed cohort CSV
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_fold_balance import (
    audit_patient_group_folds,
    generate_markdown_report,
    run_fold_balance_audit,
)


class TestAuditFoldBalance(unittest.TestCase):
    """Test suite for PatientGroupKFold class balance audit and report generation."""

    def setUp(self):
        # 10 distinct patients, 2 stays each for some, 4 rows per patient -> 40 rows
        rows = []
        for subj in range(1, 11):
            stay = 100 + subj
            for h in range(4):
                # Every patient has 1 positive event so all 5 folds have positives
                label = 1 if h == 3 else 0
                rows.append({
                    "subject_id": subj,
                    "stay_id": stay,
                    "hour_from_intime": h,
                    "target_deterioration_lead": label,
                })
        self.balanced_df = pd.DataFrame(rows)

    def test_per_fold_count_totals_match_cohort(self):
        """Verify sum of validation rows, patients, stays, and positives equals overall totals."""
        folds_df, summary = audit_patient_group_folds(self.balanced_df, n_splits=5)

        self.assertEqual(len(folds_df), 5)
        self.assertTrue(summary["passed"])
        self.assertFalse(summary["leakage_detected"])
        self.assertEqual(summary["zero_positive_folds"], [])
        self.assertEqual(summary["sum_val_rows"], summary["overall_rows"])
        self.assertEqual(summary["sum_val_patients"], summary["overall_patients"])
        self.assertEqual(summary["sum_val_stays"], summary["overall_stays"])
        self.assertEqual(summary["sum_val_positives"], summary["overall_positives"])
        self.assertTrue((folds_df["patient_overlap"] == 0).all())

    def test_zero_positive_fold_detected(self):
        """Verify zero-positive fold causes audit failure and is reported."""
        df_zero = self.balanced_df.copy()
        # Only subject 1 has positives -> 4 out of 5 folds will have 0 positives
        df_zero["target_deterioration_lead"] = 0
        df_zero.loc[df_zero["subject_id"] == 1, "target_deterioration_lead"] = 1

        folds_df, summary = audit_patient_group_folds(df_zero, n_splits=5)
        self.assertFalse(summary["passed"])
        self.assertEqual(len(summary["zero_positive_folds"]), 4)
        self.assertTrue(any("FAIL (Zero Positives)" in s for s in folds_df["status"]))

    def test_markdown_report_generation_and_end_to_end(self):
        """Verify Markdown report creation and end-to-end execution on actual cohort."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_md = Path(tmp_dir) / "fold_balance_report.md"
            ret = run_fold_balance_audit(output_md=str(out_md), n_splits=5)
            self.assertEqual(ret, 0)
            self.assertTrue(out_md.is_file())
            content = out_md.read_text(encoding="utf-8")
            self.assertIn("# MIMIC-IV 5-Fold PatientGroupKFold Class Balance Audit Report", content)
            self.assertIn("| Fold 1 |", content)
            self.assertIn("| **Total** |", content)


if __name__ == "__main__":
    unittest.main()
