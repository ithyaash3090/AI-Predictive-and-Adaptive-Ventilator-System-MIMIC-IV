"""
Unit tests for ICU stay duration physiological trajectory boxplots.
Verifies scripts/plot_vitals_boxplots.py functions:
- assign_duration_bucket
- compute_bucket_statistics (median, IQR, 5th/95th percentiles)
- format_terminal_summary
- plot_duration_boxplots (clean PNG generation and handle release)
- run_boxplots_pipeline end-to-end execution
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root and scripts directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_vitals_boxplots import (
    TIME_BUCKETS,
    assign_duration_bucket,
    compute_bucket_statistics,
    format_terminal_summary,
    plot_duration_boxplots,
    run_boxplots_pipeline,
)


class TestPlotVitalsBoxplots(unittest.TestCase):
    """Test suite for ICU stay duration bucketing, statistics, and boxplot rendering."""

    def setUp(self):
        # Synthetic hourly trajectory spanning all 4 time buckets
        hours = np.array([0, 6, 11, 12, 18, 23, 24, 36, 47, 48, 60, 72], dtype=float)
        n = len(hours)
        self.synthetic_df = pd.DataFrame({
            "hour_from_intime": hours,
            "spo2": np.linspace(92.0, 99.0, n),
            "sf_ratio": np.linspace(180.0, 320.0, n),
            "driving_pressure": np.linspace(10.0, 16.0, n),
            "respiratory_rate": np.linspace(16.0, 26.0, n),
            "heart_rate": np.linspace(70.0, 105.0, n),
            "mean_arterial_pressure": np.linspace(65.0, 88.0, n),
        })

    def test_assign_duration_bucket(self):
        """Verify hour_from_intime values map to exact expected buckets."""
        hours = pd.Series([0, 11.9, 12, 23.5, 24, 47.9, 48, 120])
        buckets = assign_duration_bucket(hours)
        expected = [
            "0-12h", "0-12h",
            "12-24h", "12-24h",
            "24-48h", "24-48h",
            "48h+", "48h+",
        ]
        self.assertEqual(buckets.tolist(), expected)

    def test_compute_bucket_statistics(self):
        """Verify median, IQR, 5th/95th percentiles across all 4 buckets and 6 indicators."""
        stats_df = compute_bucket_statistics(self.synthetic_df)
        # 6 indicators * 4 buckets = 24 rows
        self.assertEqual(len(stats_df), 24)
        self.assertEqual(set(stats_df["bucket"].unique()), set(TIME_BUCKETS))

        # Each bucket has 3 observations in synthetic_df
        self.assertTrue((stats_df["count"] == 3).all())

        # Check SpO2 in 0-12h bucket: first 3 elements of linspace(92, 99, 12)
        spo2_0_12 = stats_df[(stats_df["key"] == "spo2") & (stats_df["bucket"] == "0-12h")].iloc[0]
        vals = np.linspace(92.0, 99.0, 12)[:3]
        self.assertAlmostEqual(spo2_0_12["median"], float(np.median(vals)), places=5)
        self.assertAlmostEqual(
            spo2_0_12["iqr"],
            float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25)),
            places=5,
        )
        self.assertAlmostEqual(spo2_0_12["p05"], float(np.quantile(vals, 0.05)), places=5)
        self.assertAlmostEqual(spo2_0_12["p95"], float(np.quantile(vals, 0.95)), places=5)

    def test_format_terminal_summary(self):
        """Verify structured ASCII terminal summary formatting."""
        stats_df = compute_bucket_statistics(self.synthetic_df)
        summary = format_terminal_summary(stats_df)
        self.assertIn("ICU STAY DURATION PHYSIOLOGICAL TRAJECTORY SUMMARY", summary)
        self.assertIn("SpO2", summary)
        self.assertIn("Driving Pressure", summary)
        self.assertIn("48h+", summary)

    def test_plot_duration_boxplots_clean_generation(self):
        """Verify multi-panel boxplot PNG creation and clean file handle release."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "test_boxplots.png"
            res_path = plot_duration_boxplots(self.synthetic_df, out_png)
            self.assertTrue(res_path.is_file())
            self.assertGreater(res_path.stat().st_size, 1000)

    def test_run_boxplots_pipeline_end_to_end(self):
        """Verify end-to-end execution on processed cohort CSV."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "test_cohort_boxplots.png"
            ret = run_boxplots_pipeline(
                cohort_path="outputs/processed_mimic_cohort.csv",
                output_path=str(out_png),
            )
            self.assertEqual(ret, 0)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
