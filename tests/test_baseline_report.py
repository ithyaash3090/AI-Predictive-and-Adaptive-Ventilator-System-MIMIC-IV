"""
Unit tests for baseline model performance Markdown report generator
(scripts/generate_baseline_report.py and outputs/baseline_report.md).

Verifies:
- Zero ICD leakage enforcement on feature sets
- Report structure contains Logistic Regression (L2), Random Forest, and all 6 metrics
- Zero-emoji compliance in generated Markdown report
- End-to-end execution returning exit code 0
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generate_baseline_report import (
    generate_markdown_report,
    run_baseline_report,
    verify_zero_icd_leakage,
)
from run_quality_checks import EMOJI_PATTERN

BASELINE_REPORT_PATH = PROJECT_ROOT / "outputs" / "baseline_report.md"


class TestBaselineReport(unittest.TestCase):
    """Test suite for baseline report generation, schema, and zero-emoji compliance."""

    def test_verify_zero_icd_leakage_blocks_forbidden_columns(self) -> None:
        """Verifies ICD flags and target leakage columns raise ValueError."""
        verify_zero_icd_leakage(["spo2", "heart_rate", "pf_ratio", "driving_pressure"])

        with self.assertRaises(ValueError):
            verify_zero_icd_leakage(["spo2", "has_ards"])
        with self.assertRaises(ValueError):
            verify_zero_icd_leakage(["spo2", "instant_deterioration"])
        with self.assertRaises(ValueError):
            verify_zero_icd_leakage(["spo2", "total_diagnoses"])

    def test_generate_markdown_report_structure_and_zero_emoji(self) -> None:
        """Verifies Markdown table columns, models, and zero-emoji compliance."""
        sample_rows = [
            {
                "model": "Logistic Regression (L2)",
                "auroc": 0.9175,
                "auroc_std": 0.0219,
                "auprc": 0.7702,
                "auprc_std": 0.0378,
                "sensitivity": 0.8373,
                "specificity": 0.8566,
                "f1": 0.6548,
                "brier": 0.1040,
            },
            {
                "model": "Random Forest",
                "auroc": 0.9362,
                "auroc_std": 0.0233,
                "auprc": 0.8281,
                "auprc_std": 0.0319,
                "sensitivity": 0.7490,
                "specificity": 0.9604,
                "f1": 0.7740,
                "brier": 0.0631,
            },
        ]
        sample_meta = {
            "cohort_path": "outputs/respiratory_cohort.csv",
            "n_rows": 7324,
            "n_patients": 63,
            "n_stays": 87,
            "n_features": 28,
            "n_splits": 5,
            "threshold": 0.5,
            "positive_rate_pct": 14.5,
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_md = Path(tmp_dir) / "baseline_report.md"
            md_text = generate_markdown_report(sample_rows, sample_meta, output_path=out_md)
            self.assertTrue(out_md.is_file())
            self.assertEqual(EMOJI_PATTERN.findall(md_text), [])

            for required in [
                "Baseline Model Performance Summary Report",
                "Logistic Regression (L2)",
                "Random Forest",
                "AUROC",
                "AUPRC",
                "Sensitivity",
                "Specificity",
                "F1 Score",
                "Brier Score",
                "GroupKFold",
            ]:
                self.assertIn(required, md_text)

    def test_committed_baseline_report_valid_and_zero_emoji(self) -> None:
        """Verifies outputs/baseline_report.md exists, is complete, and has zero emojis."""
        if not BASELINE_REPORT_PATH.is_file():
            self.skipTest(f"Baseline report not yet generated at {BASELINE_REPORT_PATH}")

        text = BASELINE_REPORT_PATH.read_text(encoding="utf-8")
        self.assertEqual(EMOJI_PATTERN.findall(text), [])
        self.assertIn("Logistic Regression (L2)", text)
        self.assertIn("Random Forest", text)
        self.assertIn("AUROC", text)
        self.assertIn("AUPRC", text)
        self.assertIn("Brier Score", text)

    def test_end_to_end_execution(self) -> None:
        """Verifies end-to-end 5-fold GroupKFold baseline evaluation exits 0."""
        cohort_file = PROJECT_ROOT / "outputs" / "respiratory_cohort.csv"
        if not cohort_file.is_file():
            self.skipTest(f"Respiratory cohort CSV not found at {cohort_file}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_md = Path(tmp_dir) / "e2e_baseline_report.md"
            code = run_baseline_report(
                cohort_path=cohort_file,
                output_md=out_md,
                quiet=True,
            )
            self.assertEqual(code, 0)
            self.assertTrue(out_md.is_file())
            self.assertEqual(EMOJI_PATTERN.findall(out_md.read_text(encoding="utf-8")), [])


if __name__ == "__main__":
    unittest.main()
