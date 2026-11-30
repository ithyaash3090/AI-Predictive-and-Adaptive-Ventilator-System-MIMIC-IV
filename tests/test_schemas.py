"""
Unit tests for data preprocessing schemas and validation contracts (Task 2.4).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
import pandas as pd
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.schemas import (
    HourlyTelemetryRecord,
    PHYSIOLOGICAL_BOUNDS,
    validate_telemetry_dict,
    validate_cohort_dataframe,
    validate_zero_patient_leakage,
)


class TestDataSchemas(unittest.TestCase):
    """Test suite for Pydantic models, boundary validators, and cohort integrity."""

    def setUp(self):
        self.sample_valid_record = {
            "stay_id": 30001,
            "subject_id": 10001,
            "hadm_id": 20001,
            "hour_from_intime": 5,
            "heart_rate": 84.0,
            "respiratory_rate": 18.0,
            "spo2": 96.0,
            "mean_arterial_pressure": 78.0,
            "fio2": 0.40,
            "peep": 8.0,
            "tidal_volume": 450.0,
            "plateau_pressure": 22.0,
            "pao2": 95.0,
            "paco2": 40.0,
            "ph": 7.38,
            "lactate": 1.4,
            "driving_pressure": 14.0,
            "sf_ratio": 240.0,
            "pf_ratio": 237.5,
            "rox_index": 13.3,
            "age": 65.0,
            "gender": "M",
            "pbw_kg": 70.0,
            "instant_deterioration": 0,
            "target_deterioration_lead": 0,
        }

    def test_valid_hourly_telemetry_record_instantiation(self):
        """Verifies valid dictionary creates model without errors."""
        model = HourlyTelemetryRecord(**self.sample_valid_record)
        self.assertEqual(model.stay_id, 30001)
        self.assertEqual(model.subject_id, 10001)
        self.assertEqual(model.spo2, 96.0)
        self.assertEqual(model.ph, 7.38)

    def test_spo2_out_of_bounds_raises_error(self):
        """Verifies SpO2 > 100 or < 50 raises ValidationError."""
        bad_record_high = dict(self.sample_valid_record, spo2=105.0)
        with self.assertRaises(ValidationError):
            HourlyTelemetryRecord(**bad_record_high)

        bad_record_low = dict(self.sample_valid_record, spo2=40.0)
        with self.assertRaises(ValidationError):
            HourlyTelemetryRecord(**bad_record_low)

    def test_fio2_out_of_bounds_raises_error(self):
        """Verifies FiO2 > 1.0 or < 0.21 raises ValidationError."""
        bad_fio2 = dict(self.sample_valid_record, fio2=1.50)
        with self.assertRaises(ValidationError):
            HourlyTelemetryRecord(**bad_fio2)

    def test_ph_out_of_bounds_raises_error(self):
        """Verifies arterial pH outside 6.80-7.80 raises ValidationError."""
        bad_ph = dict(self.sample_valid_record, ph=6.40)
        with self.assertRaises(ValidationError):
            HourlyTelemetryRecord(**bad_ph)

    def test_tidal_volume_out_of_bounds_raises_error(self):
        """Verifies non-physiological tidal volume raises ValidationError."""
        bad_vt = dict(self.sample_valid_record, tidal_volume=2000.0)
        with self.assertRaises(ValidationError):
            HourlyTelemetryRecord(**bad_vt)

    def test_validate_telemetry_dict_helper(self):
        """Tests functional wrapper returns status tuple cleanly."""
        success, model, errors = validate_telemetry_dict(self.sample_valid_record)
        self.assertTrue(success)
        self.assertIsNotNone(model)
        self.assertEqual(len(errors), 0)

        bad_record = dict(self.sample_valid_record, heart_rate=350.0)
        fail_status, fail_model, fail_errs = validate_telemetry_dict(bad_record)
        self.assertFalse(fail_status)
        self.assertIsNone(fail_model)
        self.assertGreater(len(fail_errs), 0)

    def test_validate_cohort_dataframe_on_real_cohort(self):
        """Integration test verifying extracted respiratory cohort matches contract."""
        cohort_path = PROJECT_ROOT / "outputs" / "respiratory_cohort.csv"
        if not cohort_path.exists():
            cohort_path = PROJECT_ROOT / "outputs" / "processed_mimic_cohort.csv"

        df = pd.read_csv(cohort_path)
        valid, report = validate_cohort_dataframe(df, require_targets=True)

        self.assertTrue(valid, f"Cohort validation failed: {report.get('errors')}")
        self.assertGreater(report["total_rows"], 0)
        self.assertGreater(report["unique_stays"], 0)
        self.assertGreater(report["unique_patients"], 0)
        self.assertEqual(len(report["missing_required_columns"]), 0)

    def test_missing_required_column_detected(self):
        """Verifies schema flags missing core columns."""
        df_incomplete = pd.DataFrame([self.sample_valid_record]).drop(columns=["spo2"])
        valid, report = validate_cohort_dataframe(df_incomplete)

        self.assertFalse(valid)
        self.assertIn("spo2", report["missing_required_columns"])

    def test_non_chronological_hours_detected(self):
        """Verifies non-chronological time steps within an ICU stay are flagged."""
        row1 = dict(self.sample_valid_record, hour_from_intime=1)
        row2 = dict(self.sample_valid_record, hour_from_intime=5)
        row3 = dict(self.sample_valid_record, hour_from_intime=3)  # Retrograde jump

        df_bad_time = pd.DataFrame([row1, row2, row3])
        valid, report = validate_cohort_dataframe(df_bad_time)

        self.assertFalse(valid)
        self.assertTrue(any("Temporal sequence violation" in e for e in report["errors"]))

    def test_validate_zero_patient_leakage(self):
        """Verifies patient isolation detector detects overlap and clean splits."""
        train_df = pd.DataFrame({"subject_id": [101, 102, 103, 104]})
        val_df_clean = pd.DataFrame({"subject_id": [105, 106, 107]})
        val_df_leaky = pd.DataFrame({"subject_id": [103, 108, 109]})

        clean_pass, count_clean, overlap_clean = validate_zero_patient_leakage(train_df, val_df_clean)
        self.assertTrue(clean_pass)
        self.assertEqual(count_clean, 0)
        self.assertEqual(len(overlap_clean), 0)

        leaky_pass, count_leaky, overlap_leaky = validate_zero_patient_leakage(train_df, val_df_leaky)
        self.assertFalse(leaky_pass)
        self.assertEqual(count_leaky, 1)
        self.assertIn(103, overlap_leaky)


if __name__ == "__main__":
    unittest.main()
