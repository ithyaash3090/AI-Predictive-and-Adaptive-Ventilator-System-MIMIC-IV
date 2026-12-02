"""
Unit tests for flow-sheet ventilator measurements cleaning utility.
Verifies scripts/clean_ventilator_data.py functions:
- normalize_fio2_value
- normalize_minute_volume_value
- normalize_ventilator_units
- resolve_duplicate_charted_settings
- enforce_mechanical_consistency
- format_cleaning_summary & generate_markdown_report
- run_cleaning_pipeline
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

from clean_ventilator_data import (
    enforce_mechanical_consistency,
    format_cleaning_summary,
    generate_markdown_report,
    normalize_fio2_value,
    normalize_minute_volume_value,
    normalize_ventilator_units,
    resolve_duplicate_charted_settings,
    run_cleaning_pipeline,
)


class TestCleanVentilatorData(unittest.TestCase):
    """Test suite for ventilator unit normalization, duplicate resolution, and mechanics checks."""

    def test_normalize_fio2_value(self):
        """Verify FiO2 fraction-to-percentage normalization and out-of-range quarantine."""
        # Fractional inputs (0.21 - 1.0)
        val_frac, status_frac = normalize_fio2_value(0.40)
        self.assertAlmostEqual(val_frac, 40.0)
        self.assertEqual(status_frac, "normalized_fraction")

        val_frac_max, status_frac_max = normalize_fio2_value(1.0)
        self.assertAlmostEqual(val_frac_max, 100.0)
        self.assertEqual(status_frac_max, "normalized_fraction")

        # Percentage inputs (21 - 100)
        val_pct, status_pct = normalize_fio2_value(60.0)
        self.assertAlmostEqual(val_pct, 60.0)
        self.assertEqual(status_pct, "valid")

        # Out-of-range inputs
        val_zero, status_zero = normalize_fio2_value(0.0)
        self.assertTrue(np.isnan(val_zero))
        self.assertEqual(status_zero, "quarantined_out_of_range")

        val_low, status_low = normalize_fio2_value(4.0)
        self.assertTrue(np.isnan(val_low))
        self.assertEqual(status_low, "quarantined_out_of_range")

        val_high, status_high = normalize_fio2_value(120.0)
        self.assertTrue(np.isnan(val_high))
        self.assertEqual(status_high, "quarantined_out_of_range")

    def test_normalize_minute_volume_value(self):
        """Verify Minute Volume L/min vs mL/min scale normalization and quarantine."""
        val_ok, status_ok = normalize_minute_volume_value(8.5)
        self.assertAlmostEqual(val_ok, 8.5)
        self.assertEqual(status_ok, "valid")

        val_ml, status_ml = normalize_minute_volume_value(8500.0)
        self.assertAlmostEqual(val_ml, 8.5)
        self.assertEqual(status_ml, "normalized_ml_to_l")

        val_bad, status_bad = normalize_minute_volume_value(608.0)
        self.assertTrue(np.isnan(val_bad))
        self.assertEqual(status_bad, "quarantined_out_of_range")

    def test_normalize_ventilator_units_and_duplicate_resolution(self):
        """Verify batch normalization and paired setting conflict flagging."""
        df_raw = pd.DataFrame([
            # Stay 1, Hour 10: FiO2 as fraction 0.5, PEEP set=5, total=12 (conflict >5), Vt set=450, obs=460
            {"stay_id": 1, "charttime": "2150-01-01 10:15:00", "itemid": 223835, "valuenum": 0.50},
            {"stay_id": 1, "charttime": "2150-01-01 10:15:00", "itemid": 220339, "valuenum": 5.0},
            {"stay_id": 1, "charttime": "2150-01-01 10:15:00", "itemid": 224700, "valuenum": 12.0},
            {"stay_id": 1, "charttime": "2150-01-01 10:15:00", "itemid": 224684, "valuenum": 450.0},
            {"stay_id": 1, "charttime": "2150-01-01 10:15:00", "itemid": 224685, "valuenum": 460.0},
            # Stay 1, Hour 10 duplicate FiO2 reading in same hour
            {"stay_id": 1, "charttime": "2150-01-01 10:45:00", "itemid": 223835, "valuenum": 50.0},
            # Invalid Tidal Volume artifact
            {"stay_id": 1, "charttime": "2150-01-01 11:00:00", "itemid": 224685, "valuenum": 585573.0},
        ])

        df_norm, unit_stats = normalize_ventilator_units(df_raw)
        self.assertEqual(unit_stats["total_raw_rows"], 7)
        self.assertEqual(unit_stats["total_units_normalized"], 1)
        self.assertEqual(unit_stats["total_unit_quarantined"], 1)

        hourly_df, dup_stats = resolve_duplicate_charted_settings(df_norm)
        self.assertEqual(dup_stats["hourly_records"], 1)
        self.assertEqual(dup_stats["intra_hour_duplicate_readings_resolved"], 1)
        self.assertEqual(dup_stats["peep_conflicts_flagged"], 1)
        self.assertEqual(dup_stats["tidal_volume_conflicts_flagged"], 0)
        self.assertAlmostEqual(hourly_df.iloc[0]["fio2"], 50.0)
        self.assertAlmostEqual(hourly_df.iloc[0]["peep"], 12.0)

    def test_enforce_mechanical_consistency(self):
        """Verify PIP >= Pplat >= PEEP and Driving Pressure > 0 assertions."""
        hourly_df = pd.DataFrame([
            # Valid record: PIP 28 >= Pplat 20 >= PEEP 8 -> DP = 12
            {"stay_id": 1, "hour": "2150-01-01 10:00:00", "peak_insp_pressure": 28.0, "plateau_pressure": 20.0, "peep": 8.0},
            # PIP < Pplat violation: PIP 18 < Pplat 22 >= PEEP 8
            {"stay_id": 1, "hour": "2150-01-01 11:00:00", "peak_insp_pressure": 18.0, "plateau_pressure": 22.0, "peep": 8.0},
            # Pplat < PEEP violation: PIP 25, Pplat 6 < PEEP 10
            {"stay_id": 1, "hour": "2150-01-01 12:00:00", "peak_insp_pressure": 25.0, "plateau_pressure": 6.0, "peep": 10.0},
            # Zero Driving Pressure: Pplat 10 == PEEP 10 -> DP = 0
            {"stay_id": 1, "hour": "2150-01-01 13:00:00", "peak_insp_pressure": 25.0, "plateau_pressure": 10.0, "peep": 10.0},
        ])

        cleaned_df, mech_stats = enforce_mechanical_consistency(hourly_df)
        self.assertEqual(mech_stats["pip_lt_pplat_violations"], 1)
        self.assertEqual(mech_stats["pplat_lt_peep_violations"], 1)
        self.assertEqual(mech_stats["invalid_driving_pressure_records"], 2)
        self.assertEqual(mech_stats["total_invalid_mechanics_quarantined"], 3)
        self.assertEqual(mech_stats["valid_driving_pressure_after"], 2)

        # Row 0 should have DP = 12.0
        self.assertAlmostEqual(cleaned_df.iloc[0]["driving_pressure"], 12.0)
        # Row 1 should have PIP quarantined to NaN
        self.assertTrue(np.isnan(cleaned_df.iloc[1]["peak_insp_pressure"]))
        # Row 2 and 3 should have Pplat and DP quarantined to NaN
        self.assertTrue(np.isnan(cleaned_df.iloc[2]["plateau_pressure"]))
        self.assertTrue(np.isnan(cleaned_df.iloc[2]["driving_pressure"]))
        self.assertTrue(np.isnan(cleaned_df.iloc[3]["driving_pressure"]))

    def test_cleaning_summary_and_markdown_report(self):
        """Verify terminal summary formatting and markdown report file generation."""
        unit_stats = {
            "total_raw_rows": 100,
            "total_units_normalized": 5,
            "total_unit_quarantined": 2,
            "total_valid_after_unit_cleaning": 98,
            "item_summary": [
                {
                    "itemid": 223835,
                    "key": "fio2",
                    "name": "FiO2",
                    "unit": "%",
                    "raw_count": 100,
                    "normalized_count": 5,
                    "quarantined_count": 2,
                    "valid_after": 98,
                }
            ],
        }
        dup_stats = {
            "hourly_records": 50,
            "exact_timestamp_duplicates": 0,
            "intra_hour_duplicate_readings_resolved": 4,
            "peep_paired_records": 20,
            "peep_conflicts_flagged": 1,
            "tidal_volume_paired_records": 25,
            "tidal_volume_conflicts_flagged": 2,
            "total_setting_conflicts": 3,
        }
        mech_stats = {
            "records_before_mechanics_check": 50,
            "pip_lt_pplat_violations": 1,
            "pplat_lt_peep_violations": 0,
            "pip_lt_peep_violations": 0,
            "invalid_driving_pressure_records": 1,
            "total_invalid_mechanics_quarantined": 2,
            "valid_driving_pressure_after": 18,
        }

        summary = format_cleaning_summary(unit_stats, dup_stats, mech_stats)
        self.assertIn("MIMIC-IV FLOW-SHEET VENTILATOR MEASUREMENTS CLEANING SUMMARY", summary)
        self.assertIn("FiO2", summary)
        self.assertIn("PIP < Pplat Violations Quarantined:", summary)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_md = Path(tmp_dir) / "ventilator_cleaning_report.md"
            generate_markdown_report(
                unit_stats, dup_stats, mech_stats, out_md, Path("icu/chartevents.csv.gz")
            )
            self.assertTrue(out_md.is_file())
            content = out_md.read_text(encoding="utf-8")
            self.assertIn("# MIMIC-IV Ventilator Flow-Sheet Data Cleaning Report", content)
            self.assertIn("| 223835 | FiO2 | % | 100 | 5 | 2 | 98 |", content)

    def test_run_cleaning_pipeline_end_to_end(self):
        """Verify end-to-end pipeline execution on actual MIMIC-IV demo dataset."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_md = Path(tmp_dir) / "test_report.md"
            ret = run_cleaning_pipeline(output_md=str(out_md))
            self.assertEqual(ret, 0)
            self.assertTrue(out_md.is_file())


if __name__ == "__main__":
    unittest.main()
