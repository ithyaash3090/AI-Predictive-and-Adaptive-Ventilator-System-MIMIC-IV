"""
Unit tests for VIF multicollinearity analysis script (Task 4.9, Issue #102).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_quality_checks import EMOJI_PATTERN
from vif_analysis import (
    classify_vif_severity,
    compute_vif_table,
    format_vif_markdown_report,
    main as vif_main,
)


class TestVifAnalysis(unittest.TestCase):
    """Verify VIF computation on orthogonal vs correlated features and report generation."""

    def test_vif_detects_collinear_vs_orthogonal_features(self):
        rng = np.random.default_rng(42)
        x1 = rng.normal(0.0, 1.0, size=200)
        x2 = rng.normal(0.0, 1.0, size=200)
        # x3 is strongly collinear with x1
        x3 = 2.5 * x1 + rng.normal(0.0, 0.05, size=200)

        df = pd.DataFrame({
            "x1": x1,
            "x2": x2,
            "x3": x3,
        })
        vif_df = compute_vif_table(df, feature_cols=["x1", "x2", "x3"])
        vif_map = dict(zip(vif_df["feature"], vif_df["vif"]))

        self.assertGreater(vif_map["x1"], 10.0)
        self.assertGreater(vif_map["x3"], 10.0)
        self.assertLess(vif_map["x2"], 2.0)
        self.assertEqual(classify_vif_severity(vif_map["x1"]), "High (> 10)")
        self.assertEqual(classify_vif_severity(vif_map["x2"]), "Low (< 5)")

    def test_markdown_report_and_cli_execution(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_md = tmp / "vif_report.md"
            exit_code = vif_main(["--output-md", str(out_md)])
            self.assertEqual(exit_code, 0)
            self.assertTrue(out_md.is_file())

            text = out_md.read_text(encoding="utf-8")
            self.assertEqual(EMOJI_PATTERN.findall(text), [])
            self.assertIn("Variance Inflation Factor (VIF) Audit", text)
            self.assertIn("spo2_roll3h_mean", text)

            # Confirm format_vif_markdown_report handles empty table gracefully
            empty_md = format_vif_markdown_report(pd.DataFrame(columns=["feature", "vif", "r_squared", "collinearity_tier"]))
            self.assertIn("Total Audited Features**: `0`", empty_md)


if __name__ == "__main__":
    unittest.main()
