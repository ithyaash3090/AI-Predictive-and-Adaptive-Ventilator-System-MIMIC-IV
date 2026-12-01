"""
Unit tests for missing value imputation benchmark.
Verifies scripts/impute_benchmark.py functions:
- create_deterministic_mask (masking determinism & fraction)
- compute_reconstruction_errors (MAE/RMSE calculation)
- impute_global_mean, impute_global_median, impute_bounded_ffill
- forward-fill superiority on continuous clinical vitals
- run_imputation_benchmark_pipeline end-to-end execution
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

from impute_benchmark import (
    compute_reconstruction_errors,
    create_deterministic_mask,
    format_markdown_report,
    impute_bounded_ffill,
    impute_global_mean,
    impute_global_median,
    run_benchmark,
    run_imputation_benchmark_pipeline,
)


class TestImputeBenchmark(unittest.TestCase):
    """Test suite for deterministic masking, MAE/RMSE computation, and imputation strategies."""

    def test_masking_determinism(self):
        """Verify create_deterministic_mask produces identical masks for the same seed."""
        s = pd.Series(np.linspace(70.0, 110.0, 100))
        masked_a, bool_a = create_deterministic_mask(s, mask_fraction=0.15, seed=42)
        masked_b, bool_b = create_deterministic_mask(s, mask_fraction=0.15, seed=42)
        masked_c, bool_c = create_deterministic_mask(s, mask_fraction=0.15, seed=99)

        self.assertEqual(int(bool_a.sum()), 15)
        self.assertTrue(bool_a.equals(bool_b))
        self.assertTrue(masked_a.equals(masked_b))
        self.assertFalse(bool_a.equals(bool_c))

    def test_compute_reconstruction_errors(self):
        """Verify exact MAE and RMSE calculations on known masked residuals."""
        y_true = pd.Series([10.0, 20.0, 30.0, 40.0])
        y_pred = pd.Series([10.0, 22.0, 26.0, 40.0])
        mask_bool = pd.Series([False, True, True, False])

        # Masked errors: +2.0 and -4.0 -> |err| = [2, 4] -> MAE = 3.0
        # Squared errors: [4, 16] -> mean = 10.0 -> RMSE = sqrt(10.0)
        mae, rmse, count = compute_reconstruction_errors(y_true, y_pred, mask_bool)
        self.assertEqual(count, 2)
        self.assertAlmostEqual(mae, 3.0, places=6)
        self.assertAlmostEqual(rmse, np.sqrt(10.0), places=6)

    def test_forward_fill_superiority_on_continuous_vitals(self):
        """Verify bounded forward-fill outperforms global mean and median on continuous vitals."""
        # Two ICU stays with distinct stable baselines and smooth temporal drift
        hours = np.arange(50)
        stay1_hr = 65.0 + 0.1 * hours  # ~65-70 bpm
        stay2_hr = 115.0 + 0.1 * hours  # ~115-120 bpm

        df = pd.DataFrame({
            "stay_id": [1] * 50 + [2] * 50,
            "hour_from_intime": list(hours) + list(hours),
            "heart_rate": np.concatenate([stay1_hr, stay2_hr]),
            "spo2": np.concatenate([np.full(50, 98.0), np.full(50, 91.0)]),
            "respiratory_rate": np.concatenate([np.full(50, 14.0), np.full(50, 26.0)]),
            "mean_arterial_pressure": np.concatenate([np.full(50, 85.0), np.full(50, 62.0)]),
            "fio2": np.concatenate([np.full(50, 0.30), np.full(50, 0.70)]),
            "peep": np.concatenate([np.full(50, 5.0), np.full(50, 12.0)]),
        })

        results_df, overall_summary = run_benchmark(df, mask_fraction=0.15, ffill_limit=6, seed=42)
        self.assertLess(
            overall_summary["overall_ffill_mae"],
            overall_summary["overall_mean_mae"],
        )
        self.assertLess(
            overall_summary["overall_ffill_mae"],
            overall_summary["overall_median_mae"],
        )
        self.assertLess(
            overall_summary["overall_ffill_rmse"],
            overall_summary["overall_mean_rmse"],
        )
        self.assertTrue(
            all("Bounded FFill" in s for s in results_df["best_mae_strategy"])
        )

    def test_bounded_ffill_fallback_to_stay_and_global_median(self):
        """Verify bounded ffill falls back cleanly when leading values or entire stays are NaN."""
        stay_ids = pd.Series([1, 1, 1, 2, 2])
        # Stay 1 starts with NaN, then 80.0, then NaN -> leading NaN uses stay median (80.0), trailing uses ffill (80.0)
        # Stay 2 is all NaN -> falls back to global median (80.0)
        masked = pd.Series([np.nan, 80.0, np.nan, np.nan, np.nan])
        filled = impute_bounded_ffill(masked, stay_ids=stay_ids, ffill_limit=6)
        self.assertEqual(int(filled.isna().sum()), 0)
        self.assertTrue(np.allclose(filled.to_numpy(), 80.0))

    def test_end_to_end_pipeline_and_markdown_output(self):
        """Verify end-to-end execution on processed cohort CSV and report generation."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_md = Path(tmp_dir) / "imputation_benchmark_report.md"
            ret = run_imputation_benchmark_pipeline(
                cohort_path="outputs/processed_mimic_cohort.csv",
                output_md=str(out_md),
                mask_fraction=0.15,
                ffill_limit=6,
                seed=42,
            )
            self.assertEqual(ret, 0)
            self.assertTrue(out_md.is_file())
            content = out_md.read_text(encoding="utf-8")
            self.assertIn("# MIMIC-IV Missing Value Imputation Benchmark Report", content)
            self.assertIn("SpO2", content)
            self.assertIn("Heart Rate", content)
            self.assertIn("Bounded Temporal Forward-Fill", content)


if __name__ == "__main__":
    unittest.main()
