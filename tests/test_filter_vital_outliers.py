"""
Unit tests for physiological range validation and outlier filtering module.
Week 2 Task 2.3 (Issue #46) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
import pandas as pd

# Add project root and scripts directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from filter_vital_outliers import (
    CLINICAL_BOUNDS,
    REL_DATASET_DIR,
    audit_raw_chartevents,
    convert_temperature_to_celsius,
    evaluate_parameter_outliers,
    resolve_table_path,
    save_markdown_report,
    scrub_outliers_from_cohort,
)


class TestFilterVitalOutliers(unittest.TestCase):
    """Test suite for physiological boundary validation and outlier filtering."""

    def test_clinical_bounds_completeness(self):
        """Verifies that all 8 core clinical parameters are configured with valid boundaries."""
        required_keys = [
            "heart_rate",
            "respiratory_rate",
            "spo2",
            "mean_arterial_pressure",
            "temperature",
            "tidal_volume",
            "peep",
            "plateau_pressure",
        ]
        for key in required_keys:
            self.assertIn(key, CLINICAL_BOUNDS, f"Missing configuration for {key}")
            cfg = CLINICAL_BOUNDS[key]
            self.assertIn("min", cfg)
            self.assertIn("max", cfg)
            self.assertLess(cfg["min"], cfg["max"], f"Min bound must be less than max for {key}")

    def test_evaluate_parameter_outliers_synthetic(self):
        """Tests outlier identification on controlled synthetic series."""
        # Heart rate: [20, 250]
        # 10 is low outlier, 300 is high outlier, 70, 80, 90 are in-range
        series = pd.Series([10.0, 70.0, 80.0, 90.0, 300.0, None])
        res = evaluate_parameter_outliers(series, "heart_rate")

        self.assertEqual(res["total_count"], 6)
        self.assertEqual(res["valid_count"], 5)
        self.assertEqual(res["null_count"], 1)
        self.assertEqual(res["in_range_count"], 3)
        self.assertEqual(res["low_count"], 1)
        self.assertEqual(res["high_count"], 1)
        self.assertEqual(res["total_outliers"], 2)
        self.assertAlmostEqual(res["outlier_pct"], 40.0, places=1)
        self.assertEqual(res["sample_low"], [10.0])
        self.assertEqual(res["sample_high"], [300.0])

    def test_temperature_conversion(self):
        """Tests Fahrenheit to Celsius conversion for Item 223761."""
        # 98.6 F is 37.0 C
        c = convert_temperature_to_celsius(223761, 98.6)
        self.assertAlmostEqual(c, 37.0, places=1)

        # Celsius item 223762 remains unchanged
        c_direct = convert_temperature_to_celsius(223762, 37.5)
        self.assertEqual(c_direct, 37.5)

    def test_scrub_outliers_methods(self):
        """Tests mask_nan, clip, and flag outlier scrubbing modes."""
        df = pd.DataFrame({
            "heart_rate": [15.0, 75.0, 85.0, 260.0],  # 15 and 260 are outliers
            "spo2": [40.0, 95.0, 98.0, 100.0],        # 40 is outlier (< 50)
        })

        # Mode 1: mask_nan
        df_masked, counts = scrub_outliers_from_cohort(df, method="mask_nan")
        self.assertEqual(counts["heart_rate"], 2)
        self.assertEqual(counts["spo2"], 1)
        self.assertTrue(pd.isna(df_masked.loc[0, "heart_rate"]))
        self.assertTrue(pd.isna(df_masked.loc[3, "heart_rate"]))
        self.assertTrue(pd.isna(df_masked.loc[0, "spo2"]))
        self.assertEqual(df_masked.loc[1, "heart_rate"], 75.0)

        # Mode 2: clip
        df_clipped, _ = scrub_outliers_from_cohort(df, method="clip")
        self.assertEqual(df_clipped.loc[0, "heart_rate"], 20.0)
        self.assertEqual(df_clipped.loc[3, "heart_rate"], 250.0)
        self.assertEqual(df_clipped.loc[0, "spo2"], 50.0)

        # Mode 3: flag
        df_flagged, _ = scrub_outliers_from_cohort(df, method="flag")
        self.assertIn("outlier_heart_rate", df_flagged.columns)
        self.assertEqual(df_flagged.loc[0, "outlier_heart_rate"], 1)
        self.assertEqual(df_flagged.loc[1, "outlier_heart_rate"], 0)

    def test_audit_raw_chartevents_on_demo_data(self):
        """Verifies audit execution against actual MIMIC-IV demo dataset."""
        base_dir = PROJECT_ROOT / REL_DATASET_DIR
        results = audit_raw_chartevents(base_dir)

        self.assertIn("total_audited_records", results)
        self.assertGreater(results["total_audited_records"], 50000)
        self.assertGreaterEqual(results["overall_impact_pct"], 0.0)
        self.assertLess(results["overall_impact_pct"], 5.0)  # Total outliers should be small

    def test_save_markdown_report(self):
        """Verifies report generation to temporary path without errors."""
        base_dir = PROJECT_ROOT / REL_DATASET_DIR
        raw_res = audit_raw_chartevents(base_dir)

        test_out = PROJECT_ROOT / "outputs" / "test_outliers_report.md"
        try:
            save_markdown_report(raw_res, None, test_out)
            self.assertTrue(test_out.exists())
            content = test_out.read_text(encoding="utf-8")
            self.assertIn("Physiological Vital Signs Range Validation", content)
            self.assertIn("Heart Rate", content)
        finally:
            if test_out.exists():
                test_out.unlink()


if __name__ == "__main__":
    unittest.main()
