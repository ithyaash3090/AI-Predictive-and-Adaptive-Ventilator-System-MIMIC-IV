"""
Unit tests for clinical vitals and ventilator mechanics correlation matrix analysis.
Verifies scripts/plot_correlations.py functions:
- resolve_cohort_path
- load_cohort_and_extract_parameters
- compute_correlation_matrices
- extract_pairwise_correlations
- format_tabular_summary
- plot_correlation_heatmap
- run_correlation_pipeline end-to-end execution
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

from plot_correlations import (
    CLINICAL_PARAM_SPECS,
    compute_correlation_matrices,
    extract_pairwise_correlations,
    format_tabular_summary,
    load_cohort_and_extract_parameters,
    plot_correlation_heatmap,
    resolve_cohort_path,
    run_correlation_pipeline,
)


class TestPlotCorrelations(unittest.TestCase):
    """Test suite for clinical correlation matrix calculation, reporting, and plotting."""

    def setUp(self):
        # Create a synthetic DataFrame with known correlations
        np.random.seed(42)
        n = 100
        x = np.linspace(10, 50, n)
        # y is perfectly collinear with x
        y = 2.0 * x + 5.0
        # z is independent noise
        z = np.random.normal(loc=100, scale=15, size=n)
        # w is negatively correlated with x
        w = -1.5 * x + 100.0

        self.synthetic_df = pd.DataFrame({
            "heart_rate": x,
            "respiratory_rate": y,
            "spo2": z,
            "mean_arterial_pressure": w,
            "peep": np.linspace(5, 15, n),
            "plateau_pressure": np.linspace(15, 35, n),
            "driving_pressure": np.linspace(10, 20, n),
            "sf_ratio": np.linspace(200, 450, n),
            "pf_ratio": np.linspace(150, 400, n),
            "rox_index": np.linspace(3, 15, n),
            "tidal_volume": np.linspace(300, 600, n),
            "temperature": np.linspace(36.5, 38.5, n),
        })

    def test_resolve_cohort_path_default(self):
        """Verify default cohort resolution finds processed cohort or fallback."""
        path = resolve_cohort_path()
        self.assertTrue(path.is_file())
        self.assertTrue(path.name.endswith(".csv"))

    def test_resolve_cohort_path_invalid(self):
        """Verify FileNotFoundError raised for non-existent custom path."""
        with self.assertRaises(FileNotFoundError):
            resolve_cohort_path("non_existent_cohort_file.csv")

    def test_load_cohort_and_extract_parameters(self):
        """Verify parameters extraction from CSV returns correct numeric columns and labels."""
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as f:
            self.synthetic_df.to_csv(f.name, index=False)
            tmp_path = Path(f.name)

        try:
            df_extracted, labels = load_cohort_and_extract_parameters(tmp_path)
            self.assertEqual(df_extracted.shape[0], 100)
            self.assertIn("heart_rate", df_extracted.columns)
            self.assertIn("driving_pressure", df_extracted.columns)
            self.assertIn("temperature", df_extracted.columns)
            self.assertEqual(labels["heart_rate"], "Heart Rate")
            self.assertEqual(labels["driving_pressure"], "Driving Pressure")
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def test_load_cohort_no_matching_columns_raises_error(self):
        """Verify ValueError raised when no clinical parameters match in CSV."""
        df_invalid = pd.DataFrame({"col_a": [1, 2, 3], "col_b": [4, 5, 6]})
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as f:
            df_invalid.to_csv(f.name, index=False)
            tmp_path = Path(f.name)

        try:
            with self.assertRaises(ValueError):
                load_cohort_and_extract_parameters(tmp_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def test_compute_correlation_matrices(self):
        """Verify Pearson and Spearman matrices have proper shapes, diagonal 1.0, and symmetry."""
        sub_df = self.synthetic_df[["heart_rate", "respiratory_rate", "spo2"]]
        pearson_corr, spearman_corr = compute_correlation_matrices(sub_df)

        self.assertEqual(pearson_corr.shape, (3, 3))
        self.assertEqual(spearman_corr.shape, (3, 3))

        # Diagonal entries must be exactly 1.0
        for col in sub_df.columns:
            self.assertAlmostEqual(pearson_corr.loc[col, col], 1.0)
            self.assertAlmostEqual(spearman_corr.loc[col, col], 1.0)

        # Symmetry check
        self.assertAlmostEqual(
            pearson_corr.loc["heart_rate", "respiratory_rate"],
            pearson_corr.loc["respiratory_rate", "heart_rate"],
        )

        # Perfect linear correlation between x and y
        self.assertAlmostEqual(pearson_corr.loc["heart_rate", "respiratory_rate"], 1.0, places=5)
        self.assertAlmostEqual(spearman_corr.loc["heart_rate", "respiratory_rate"], 1.0, places=5)

    def test_extract_pairwise_correlations(self):
        """Verify extraction of unique upper-triangle correlation pairs."""
        sub_df = self.synthetic_df[["heart_rate", "respiratory_rate", "spo2"]]
        pearson_corr, _ = compute_correlation_matrices(sub_df)
        labels = {"heart_rate": "HR", "respiratory_rate": "RR", "spo2": "SpO2"}

        pairs_df = extract_pairwise_correlations(pearson_corr, labels)

        # For 3 features, unique pairs = 3 * 2 / 2 = 3
        self.assertEqual(len(pairs_df), 3)
        self.assertIn("abs_correlation", pairs_df.columns)
        self.assertIn("strength", pairs_df.columns)

        # First pair should be the strongest (|r| == 1.0)
        top_row = pairs_df.iloc[0]
        self.assertAlmostEqual(top_row["abs_correlation"], 1.0, places=5)
        self.assertEqual(top_row["strength"], "Strong")

    def test_format_tabular_summary(self):
        """Verify tabular summary formatting outputs expected section headers and content."""
        sub_df = self.synthetic_df[["heart_rate", "respiratory_rate", "driving_pressure", "plateau_pressure"]]
        pearson_corr, spearman_corr = compute_correlation_matrices(sub_df)
        labels = {
            "heart_rate": "Heart Rate",
            "respiratory_rate": "Respiratory Rate",
            "driving_pressure": "Driving Pressure",
            "plateau_pressure": "Plateau Pressure",
        }
        pearson_pairs = extract_pairwise_correlations(pearson_corr, labels)
        spearman_pairs = extract_pairwise_correlations(spearman_corr, labels)

        summary = format_tabular_summary(spearman_pairs, pearson_pairs, top_n=5)
        self.assertIn("CLINICAL VITALS & VENTILATOR MECHANICS CORRELATION SUMMARY", summary)
        self.assertIn("Top 5 Pairwise Spearman Correlations", summary)
        self.assertIn("Top 5 Pairwise Pearson Correlations", summary)
        self.assertIn("Key Clinical Collinearities Identified:", summary)

    def test_plot_correlation_heatmap(self):
        """Verify rendering and file saving of correlation heatmap PNG."""
        sub_df = self.synthetic_df[["heart_rate", "respiratory_rate", "spo2", "driving_pressure"]]
        pearson_corr, spearman_corr = compute_correlation_matrices(sub_df)
        labels = {c: c.replace("_", " ").title() for c in sub_df.columns}

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "test_heatmap.png"
            res_path = plot_correlation_heatmap(pearson_corr, spearman_corr, labels, out_png)

            self.assertTrue(res_path.is_file())
            self.assertGreater(res_path.stat().st_size, 1000)

    def test_run_correlation_pipeline_end_to_end(self):
        """Verify end-to-end execution of correlation pipeline on actual cohort data."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "test_pipeline_heatmap.png"
            ret = run_correlation_pipeline(
                cohort_path="outputs/processed_mimic_cohort.csv",
                output_path=str(out_png),
                top_n=5,
            )
            self.assertEqual(ret, 0)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
