"""
Unit tests for paired PaO2/FiO2 vs SpO2/FiO2 oxygenation analysis
(scripts/plot_oxygenation_ratios.py).

Verifies:
- Paired observation filtering and physiological bounds enforcement
- Pearson r, Spearman rho, and linear regression fit (S/F = slope * P/F + intercept)
- Berlin ARDS hypoxemia band counts and concordance calculations
- Zero-emoji Markdown report generation
- Clean PNG scatter chart generation and plt.close('all') handle cleanup
- End-to-end execution on cohort CSV returning exit code 0
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_oxygenation_ratios import (
    BAND_ORDER,
    classify_pf_band,
    classify_sf_band,
    compute_oxygenation_metrics,
    filter_paired_observations,
    format_terminal_summary,
    generate_markdown_report,
    render_oxygenation_scatter,
    run_oxygenation_analysis,
)


class TestPlotOxygenationRatios(unittest.TestCase):
    """Test suite for paired P/F vs S/F regression, band counts, and plotting."""

    def setUp(self) -> None:
        # Exact linear relationship: S/F = 0.8 * P/F + 64
        # Includes points in all 4 Berlin ARDS bands + out-of-bounds/null rows
        pf_vals = [80.0, 90.0, 150.0, 180.0, 240.0, 280.0, 340.0, 400.0]
        sf_vals = [0.8 * x + 64.0 for x in pf_vals]  # 128, 136, 184, 208, 256, 288, 336, 384
        self.synthetic_df = pd.DataFrame({
            "pf_ratio": pf_vals + [950.0, np.nan],   # 1 outlier (>700) + 1 NaN
            "sf_ratio": sf_vals + [300.0, 220.0],
        })

    def test_filter_paired_observations_and_bounds(self) -> None:
        """Verifies null removal and physiological bounds filtering."""
        filtered, counts = filter_paired_observations(self.synthetic_df)
        self.assertEqual(counts["n_total"], 10)
        self.assertEqual(counts["n_paired_raw"], 9)
        self.assertEqual(counts["n_filtered"], 8)
        self.assertEqual(counts["n_outliers_removed"], 1)
        self.assertEqual(len(filtered), 8)

    def test_regression_and_correlation_statistics(self) -> None:
        """Verifies exact Pearson r, Spearman rho, slope, intercept, and R^2."""
        filtered, counts = filter_paired_observations(self.synthetic_df)
        metrics = compute_oxygenation_metrics(filtered, counts=counts)

        self.assertAlmostEqual(metrics["pearson_r"], 1.0, places=4)
        self.assertAlmostEqual(metrics["spearman_rho"], 1.0, places=4)
        self.assertAlmostEqual(metrics["slope"], 0.8, places=4)
        self.assertAlmostEqual(metrics["intercept"], 64.0, places=4)
        self.assertAlmostEqual(metrics["r_squared"], 1.0, places=4)

    def test_berlin_band_counts_and_concordance(self) -> None:
        """Verifies Berlin ARDS hypoxemia band counts and 100% concordance on aligned data."""
        filtered, counts = filter_paired_observations(self.synthetic_df)
        metrics = compute_oxygenation_metrics(filtered, counts=counts)

        self.assertAlmostEqual(metrics["overall_concordance_pct"], 100.0, places=2)
        self.assertAlmostEqual(metrics["within_one_band_pct"], 100.0, places=2)

        band_map = {b["band"]: b for b in metrics["band_summary"]}
        for b_name in BAND_ORDER:
            self.assertEqual(band_map[b_name]["count"], 2)
            self.assertAlmostEqual(band_map[b_name]["concordance_pct"], 100.0, places=2)

    def test_band_classification_boundaries(self) -> None:
        """Verifies exact P/F and S/F band boundary cutoffs."""
        self.assertEqual(classify_pf_band(100.0), "Severe")
        self.assertEqual(classify_pf_band(100.1), "Moderate")
        self.assertEqual(classify_pf_band(200.0), "Moderate")
        self.assertEqual(classify_pf_band(250.0), "Mild")
        self.assertEqual(classify_pf_band(300.0), "Mild")
        self.assertEqual(classify_pf_band(300.1), "Normal")

        self.assertEqual(classify_sf_band(148.0), "Severe")
        self.assertEqual(classify_sf_band(235.0), "Moderate")
        self.assertEqual(classify_sf_band(315.0), "Mild")
        self.assertEqual(classify_sf_band(316.0), "Normal")

    def test_empty_dataframe_handling(self) -> None:
        """Verifies compute_oxygenation_metrics handles empty data without errors."""
        empty_df = pd.DataFrame(columns=["pf_ratio", "sf_ratio"])
        filtered, counts = filter_paired_observations(empty_df)
        metrics = compute_oxygenation_metrics(filtered, counts=counts)

        self.assertEqual(metrics["n_filtered"], 0)
        self.assertTrue(np.isnan(metrics["pearson_r"]))
        self.assertEqual(metrics["overall_concordance_pct"], 0.0)

    def test_render_scatter_and_markdown_report(self) -> None:
        """Verifies clean PNG generation, plt.close('all') cleanup, and markdown report."""
        filtered, counts = filter_paired_observations(self.synthetic_df)
        metrics = compute_oxygenation_metrics(filtered, counts=counts)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "oxygenation_ratios_scatter.png"
            out_md = Path(tmp_dir) / "oxygenation_ratios_report.md"

            res_png = render_oxygenation_scatter(filtered, metrics, output_path=out_png, dpi=100)
            self.assertEqual(res_png, out_png)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 5000)

            with open(out_png, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")

            self.assertEqual(len(plt.get_fignums()), 0)

            md_text = generate_markdown_report(metrics, output_path=out_md)
            self.assertTrue(out_md.is_file())
            self.assertIn("Pearson Correlation (r)", md_text)
            self.assertIn("Berlin ARDS Hypoxemia Band Concordance", md_text)

            summary = format_terminal_summary(metrics)
            self.assertIn("MIMIC-IV PAIRED OXYGENATION INDICES ANALYSIS", summary)

    def test_run_oxygenation_analysis_end_to_end(self) -> None:
        """Verifies end-to-end execution on cohort CSV returns 0 and writes artifacts."""
        cohort_file = PROJECT_ROOT / "outputs" / "processed_mimic_cohort.csv"
        if not cohort_file.is_file():
            self.skipTest(f"Processed cohort not found at {cohort_file}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "e2e_scatter.png"
            out_md = Path(tmp_dir) / "e2e_report.md"
            code = run_oxygenation_analysis(
                cohort_path=cohort_file,
                output_png=out_png,
                output_md=out_md,
                dpi=100,
                quiet=True,
            )
            self.assertEqual(code, 0)
            self.assertTrue(out_png.is_file())
            self.assertTrue(out_md.is_file())
            self.assertEqual(len(plt.get_fignums()), 0)


if __name__ == "__main__":
    unittest.main()
