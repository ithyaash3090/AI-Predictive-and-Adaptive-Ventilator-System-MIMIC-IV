"""
Unit tests for feature distribution shift analysis
(scripts/plot_feature_distributions.py).

Verifies:
- Variance reduction, skewness, IQR, and KS shift calculations
- Comparative histogram/KDE PNG plot generation and plt.close('all') cleanup
- Zero-emoji Markdown report generation
- End-to-end execution returning exit code 0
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

from plot_feature_distributions import (
    compute_distribution_shifts,
    generate_markdown_report,
    render_feature_distributions,
    run_feature_distribution_analysis,
)
from run_quality_checks import EMOJI_PATTERN
from src.features.rolling import generate_rolling_features


class TestPlotFeatureDistributions(unittest.TestCase):
    """Test suite for distribution shift metrics, plotting, and reporting."""

    def setUp(self) -> None:
        # Oscillating raw signal so 3h rolling mean strictly reduces variance
        hours = list(range(24))
        osc = [90.0 + (6.0 if h % 2 == 0 else -6.0) for h in hours]
        self.synthetic_df = pd.DataFrame({
            "stay_id": [1] * 24,
            "hour_from_intime": hours,
            "spo2": osc,
            "heart_rate": [80.0 + (10.0 if h % 2 == 0 else -10.0) for h in hours],
            "respiratory_rate": [20.0 + (4.0 if h % 2 == 0 else -4.0) for h in hours],
            "pf_ratio": [220.0 + (30.0 if h % 2 == 0 else -30.0) for h in hours],
            "sf_ratio": [240.0 + (20.0 if h % 2 == 0 else -20.0) for h in hours],
            "driving_pressure": [12.0 + (2.0 if h % 2 == 0 else -2.0) for h in hours],
        })

    def test_compute_distribution_shifts_variance_reduction(self) -> None:
        """Verifies rolling mean reduces variance and computes IQR, skew, and KS stats."""
        df_rolled = generate_rolling_features(self.synthetic_df, window_hours=3)
        shift_df = compute_distribution_shifts(df_rolled, window_hours=3)

        self.assertEqual(len(shift_df), 6)
        for _, row in shift_df.iterrows():
            self.assertGreater(row["variance_reduction_pct"], 0.0)
            self.assertGreaterEqual(row["ks_stat"], 0.0)
            self.assertLessEqual(row["ks_stat"], 1.0)

    def test_render_plot_and_markdown_report(self) -> None:
        """Verifies PNG plot creation, plt.close('all') cleanup, and zero-emoji Markdown."""
        df_rolled = generate_rolling_features(self.synthetic_df, window_hours=3)
        shift_df = compute_distribution_shifts(df_rolled, window_hours=3)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "feature_distributions.png"
            out_md = Path(tmp_dir) / "feature_distributions_report.md"

            res_png = render_feature_distributions(df_rolled, shift_df, output_path=out_png, dpi=100)
            self.assertEqual(res_png, out_png)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 5000)

            with open(out_png, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")

            self.assertEqual(len(plt.get_fignums()), 0)

            md_text = generate_markdown_report(shift_df, output_path=out_md)
            self.assertTrue(out_md.is_file())
            self.assertEqual(EMOJI_PATTERN.findall(md_text), [])
            self.assertIn("Variance Reduction", md_text)

    def test_end_to_end_on_cohort(self) -> None:
        """Verifies end-to-end execution on cohort CSV exits with code 0."""
        cohort_file = PROJECT_ROOT / "outputs" / "respiratory_cohort.csv"
        if not cohort_file.is_file():
            self.skipTest(f"Respiratory cohort CSV not found at {cohort_file}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "e2e_features.png"
            out_md = Path(tmp_dir) / "e2e_features_report.md"
            code = run_feature_distribution_analysis(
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
