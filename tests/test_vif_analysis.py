"""
Unit tests for Variance Inflation Factor (VIF) & multicollinearity analysis
(scripts/vif_analysis.py).

Verifies:
- VIF math on synthetic orthogonal columns (VIF ~ 1.0) vs collinear columns (VIF > 10)
- Median imputation of missing values and zero-variance column exclusion
- Collinearity tier classification (Low, Moderate, High)
- Zero-emoji Markdown report generation
- End-to-end execution on cohort CSV returning exit code 0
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
    classify_vif_tier,
    compute_vif_scores,
    format_terminal_summary,
    generate_markdown_report,
    run_vif_analysis,
)


class TestVIFAnalysis(unittest.TestCase):
    """Test suite for VIF computation, imputation, tiering, and reporting."""

    def test_orthogonal_columns_have_unit_vif(self) -> None:
        """Verifies orthogonal predictors yield VIF close to 1.0 (Low collinearity)."""
        t = np.linspace(0, 2 * np.pi, 100, endpoint=False)
        df = pd.DataFrame({
            "ortho_1": np.cos(t),
            "ortho_2": np.sin(t),
            "ortho_3": np.cos(2 * t),
        })
        vif_df, dropped = compute_vif_scores(df)
        self.assertEqual(dropped, [])
        self.assertEqual(len(vif_df), 3)
        for _, row in vif_df.iterrows():
            self.assertAlmostEqual(row["vif"], 1.0, places=2)
            self.assertEqual(row["collinearity_tier"], "Low")
            self.assertFalse(row["redundant_flag"])

    def test_correlated_columns_flagged_high_vif(self) -> None:
        """Verifies strongly collinear predictors produce VIF > 10 and redundant_flag=True."""
        rng = np.random.default_rng(42)
        x1 = np.linspace(0.0, 10.0, 100)
        x2 = 2.5 * x1 + rng.normal(0.0, 0.05, size=100)
        x_indep = rng.normal(0.0, 1.0, size=100)

        df = pd.DataFrame({
            "x1": x1,
            "x2_collinear": x2,
            "x_independent": x_indep,
        })
        vif_df, _ = compute_vif_scores(df)
        vif_map = vif_df.set_index("feature")

        self.assertGreater(vif_map.loc["x1", "vif"], 10.0)
        self.assertGreater(vif_map.loc["x2_collinear", "vif"], 10.0)
        self.assertTrue(vif_map.loc["x1", "redundant_flag"])
        self.assertEqual(vif_map.loc["x1", "collinearity_tier"], "High")
        self.assertLess(vif_map.loc["x_independent", "vif"], 5.0)
        self.assertEqual(vif_map.loc["x_independent", "collinearity_tier"], "Low")

    def test_median_imputation_and_constant_exclusion(self) -> None:
        """Verifies NaN median imputation and dropping of constant/all-NaN columns."""
        df = pd.DataFrame({
            "a": [1.0, 2.0, np.nan, 4.0, 5.0],
            "b": [5.0, 3.0, 4.0, np.nan, 1.0],
            "const_col": [7.0, 7.0, 7.0, 7.0, 7.0],
            "empty_col": [np.nan] * 5,
        })
        vif_df, dropped = compute_vif_scores(df)
        self.assertIn("const_col", dropped)
        self.assertIn("empty_col", dropped)
        self.assertEqual(set(vif_df["feature"]), {"a", "b"})

    def test_classify_vif_tier_boundaries(self) -> None:
        """Verifies Low (<5), Moderate (5-10), and High (>10) tier thresholds."""
        self.assertEqual(classify_vif_tier(1.0), "Low")
        self.assertEqual(classify_vif_tier(4.99), "Low")
        self.assertEqual(classify_vif_tier(5.0), "Moderate")
        self.assertEqual(classify_vif_tier(10.0), "Moderate")
        self.assertEqual(classify_vif_tier(10.01), "High")
        self.assertEqual(classify_vif_tier(float("inf")), "High")

    def test_markdown_report_and_terminal_output(self) -> None:
        """Verifies zero-emoji Markdown report highlights Low, Moderate, and High groups."""
        sample_vif = pd.DataFrame([
            {"feature": "f_high", "r_squared": 0.95, "vif": 20.0, "collinearity_tier": "High", "redundant_flag": True},
            {"feature": "f_mod", "r_squared": 0.85, "vif": 6.67, "collinearity_tier": "Moderate", "redundant_flag": False},
            {"feature": "f_low", "r_squared": 0.20, "vif": 1.25, "collinearity_tier": "Low", "redundant_flag": False},
        ])
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_md = Path(tmp_dir) / "vif_report.md"
            md_text = generate_markdown_report(sample_vif, ["const_col"], output_path=out_md)
            self.assertTrue(out_md.is_file())
            self.assertEqual(EMOJI_PATTERN.findall(md_text), [])
            self.assertIn("High Collinearity / Redundant Predictors (VIF > 10)", md_text)
            self.assertIn("Moderate Collinearity Features (5 <= VIF <= 10)", md_text)
            self.assertIn("Low Collinearity Features (VIF < 5)", md_text)

            term_txt = format_terminal_summary(sample_vif, ["const_col"])
            self.assertIn("VARIANCE INFLATION FACTOR", term_txt)

    def test_end_to_end_on_cohort(self) -> None:
        """Verifies end-to-end execution on cohort CSV exits 0 and writes report."""
        cohort_file = PROJECT_ROOT / "outputs" / "respiratory_cohort.csv"
        if not cohort_file.is_file():
            self.skipTest(f"Respiratory cohort CSV not found at {cohort_file}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_md = Path(tmp_dir) / "e2e_vif_report.md"
            code = run_vif_analysis(
                cohort_path=cohort_file,
                output_md=out_md,
                quiet=True,
            )
            self.assertEqual(code, 0)
            self.assertTrue(out_md.is_file())
            self.assertIn("High Collinearity", out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
