"""
Unit tests for patient exclusion criteria and cohort quality control filters (Task 2.12).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.extractor import MimicIvExtractor


class TestPatientQCFilters(unittest.TestCase):
    """Tests pediatric exclusion, short-stay exclusion, missing vital exclusion, and attrition."""

    def setUp(self):
        self.extractor = MimicIvExtractor()
        self.t0 = pd.Timestamp("2026-02-01 00:00:00")

        self.cohort = pd.DataFrame([
            # Stay 1: Valid adult stay (LOS = 10h, HR + SpO2 across 4 distinct hours)
            {"stay_id": 1, "subject_id": 101, "hadm_id": 201, "intime": self.t0, "outtime": self.t0 + pd.Timedelta(hours=10), "anchor_age": 64, "gender": "M", "pbw_kg": 70.0},
            # Stay 2: Pediatric admission (anchor_age = 15 < 18) -> excluded at stage 1
            {"stay_id": 2, "subject_id": 102, "hadm_id": 202, "intime": self.t0, "outtime": self.t0 + pd.Timedelta(hours=12), "anchor_age": 15, "gender": "F", "pbw_kg": 56.0},
            # Stay 3: Ultra-short ICU LOS (2.5h < 4h) -> excluded at stage 2
            {"stay_id": 3, "subject_id": 103, "hadm_id": 203, "intime": self.t0, "outtime": self.t0 + pd.Timedelta(hours=2.5), "anchor_age": 55, "gender": "M", "pbw_kg": 70.0},
            # Stay 4: Missing baseline SpO2 telemetry -> excluded at stage 3a
            {"stay_id": 4, "subject_id": 104, "hadm_id": 204, "intime": self.t0, "outtime": self.t0 + pd.Timedelta(hours=10), "anchor_age": 71, "gender": "F", "pbw_kg": 56.0},
            # Stay 5: Sparse telemetry (only 2 distinct hourly bins < 3) -> excluded at stage 3b
            {"stay_id": 5, "subject_id": 105, "hadm_id": 205, "intime": self.t0, "outtime": self.t0 + pd.Timedelta(hours=8), "anchor_age": 59, "gender": "M", "pbw_kg": 70.0},
        ])

        chart_rows = []
        # Stay 1: full 4 hours of HR & SpO2 + ventilator params
        for h in range(4):
            ts = self.t0 + pd.Timedelta(hours=h)
            chart_rows.extend([
                {"stay_id": 1, "charttime": ts, "item_name": "heart_rate", "valuenum": 82.0},
                {"stay_id": 1, "charttime": ts, "item_name": "spo2", "valuenum": 95.0},
                {"stay_id": 1, "charttime": ts, "item_name": "respiratory_rate", "valuenum": 18.0},
                {"stay_id": 1, "charttime": ts, "item_name": "fio2", "valuenum": 0.4},
                {"stay_id": 1, "charttime": ts, "item_name": "peep_set", "valuenum": 6.0},
                {"stay_id": 1, "charttime": ts, "item_name": "tidal_volume_set", "valuenum": 420.0},
            ])
        # Stay 4: only heart_rate, zero spo2
        for h in range(4):
            ts = self.t0 + pd.Timedelta(hours=h)
            chart_rows.append({"stay_id": 4, "charttime": ts, "item_name": "heart_rate", "valuenum": 78.0})
        # Stay 5: has HR + SpO2 but only in 2 distinct hours
        for h in range(2):
            ts = self.t0 + pd.Timedelta(hours=h)
            chart_rows.extend([
                {"stay_id": 5, "charttime": ts, "item_name": "heart_rate", "valuenum": 90.0},
                {"stay_id": 5, "charttime": ts, "item_name": "spo2", "valuenum": 94.0},
            ])
        self.df_chart = pd.DataFrame(chart_rows)

    def test_sequential_attrition_funnel_counts(self):
        """Verifies each exclusion rule removes the exact expected stays and logs attrition."""
        filtered, report = self.extractor.apply_quality_control_filters(
            cohort=self.cohort,
            df_chart=self.df_chart,
            min_age=18,
            min_los_hours=4.0,
            min_hourly_intervals=3,
            required_vitals=("heart_rate", "spo2"),
        )

        self.assertEqual(report["initial_stays"], 5)
        self.assertEqual(report["initial_patients"], 5)
        self.assertEqual(report["excluded_pediatric_stays"], 1)
        self.assertEqual(report["excluded_short_los_stays"], 1)
        self.assertEqual(report["excluded_missing_core_telemetry"], 1)
        self.assertEqual(report["excluded_insufficient_hourly_intervals"], 1)
        self.assertEqual(report["total_excluded_stays"], 4)
        self.assertEqual(report["final_stays"], 1)
        self.assertEqual(report["final_patients"], 1)
        self.assertEqual(filtered["stay_id"].tolist(), [1])
        self.assertEqual(report["missing_telemetry_breakdown"]["spo2"], 1)
        self.assertEqual(report["missing_telemetry_breakdown"]["heart_rate"], 0)

    def test_integrated_extract_qc_filtered_timeseries(self):
        """Verifies end-to-end integration of QC filter with build_hourly_timeseries and labeling."""
        df_diag = pd.DataFrame([{"hadm_id": 201, "has_respiratory_failure": 0, "has_ards": 0, "has_pneumonia": 0, "has_copd": 0, "has_sepsis": 0}])
        df_lab = pd.DataFrame([
            {"subject_id": 101, "hadm_id": 201, "charttime": self.t0, "item_name": "ph", "valuenum": 7.38},
            {"subject_id": 101, "hadm_id": 201, "charttime": self.t0, "item_name": "paco2", "valuenum": 42.0},
            {"subject_id": 101, "hadm_id": 201, "charttime": self.t0, "item_name": "pao2", "valuenum": 95.0},
        ])
        df_labeled, report = self.extractor.extract_qc_filtered_timeseries(
            cohort=self.cohort,
            df_chart=self.df_chart,
            df_lab=df_lab,
            df_diag=df_diag,
        )

        self.assertEqual(df_labeled["stay_id"].unique().tolist(), [1])
        self.assertIn("target_deterioration_lead", df_labeled.columns)
        self.assertEqual(report["final_stays"], 1)

    def test_all_stays_excluded_raises_value_error(self):
        """Verifies clear ValueError when strict QC criteria exclude all stays."""
        with self.assertRaises(ValueError):
            self.extractor.extract_qc_filtered_timeseries(
                cohort=self.cohort,
                df_chart=self.df_chart,
                df_lab=pd.DataFrame(),
                df_diag=pd.DataFrame(),
                min_age=99,
            )

    def test_demo_dataset_qc_filter_integration(self):
        """Integration test executing QC filters on actual MIMIC-IV demo cohort."""
        cohort = self.extractor.load_cohort()
        df_chart = self.extractor.extract_chartevents(cohort["stay_id"].unique())
        filtered, report = self.extractor.apply_quality_control_filters(
            cohort=cohort,
            df_chart=df_chart,
            min_age=18,
            min_los_hours=4.0,
            min_hourly_intervals=3,
        )

        self.assertGreater(report["final_stays"], 130)
        self.assertEqual(report["excluded_pediatric_stays"], 0)
        self.assertGreaterEqual(report["excluded_short_los_stays"], 1)
        self.assertEqual(len(filtered), report["final_stays"])


if __name__ == "__main__":
    unittest.main()
