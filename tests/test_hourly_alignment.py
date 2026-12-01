"""
Unit tests for refined hourly grid alignment algorithm in src/data/extractor.py (Task 2.8).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.extractor import MimicIvExtractor
from src.data.schemas import validate_cohort_dataframe


class TestHourlyGridAlignment(unittest.TestCase):
    """Tests gapless hourly alignment, causal bounds, coalesce safety, and schema validation."""

    def setUp(self):
        self.extractor = MimicIvExtractor()
        self.base_time = pd.Timestamp("2026-01-10 08:15:00")
        self.cohort = pd.DataFrame([
            {
                "stay_id": 5001,
                "subject_id": 1001,
                "hadm_id": 2001,
                "intime": self.base_time,
                "outtime": self.base_time + pd.Timedelta(hours=5),
                "anchor_age": 62,
                "gender": "M",
                "pbw_kg": 70.0,
            }
        ])
        self.df_diag = pd.DataFrame([
            {
                "hadm_id": 2001,
                "has_respiratory_failure": 1,
                "has_ards": 0,
                "has_pneumonia": 0,
                "has_copd": 0,
                "has_sepsis": 0,
            }
        ])

    def test_gapless_continuous_hourly_grid_preserved(self):
        """Verifies intermediate missing hours remain on the grid and are aligned contiguously."""
        # Observations only at hour 0 and hour 4 (gaps at hours 1, 2, 3)
        df_chart = pd.DataFrame([
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "heart_rate", "valuenum": 80.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "respiratory_rate", "valuenum": 18.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "spo2", "valuenum": 96.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "fio2", "valuenum": 0.40},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "peep_set", "valuenum": 8.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "tidal_volume_set", "valuenum": 420.0},
            {"stay_id": 5001, "charttime": self.base_time + pd.Timedelta(hours=4), "item_name": "heart_rate", "valuenum": 92.0},
        ])
        df_lab = pd.DataFrame()  # Empty labs to test clean timestamp column normalization

        df_ts = self.extractor.build_hourly_timeseries(
            self.cohort, df_chart, df_lab, self.df_diag, ffill_limit=2, bfill_limit=0
        )

        # Continuous grid from 08:00 to 14:00 (hours 0..6) -> 7 rows without missing hours
        hours = df_ts["hour_from_intime"].tolist()
        self.assertEqual(hours, list(range(len(hours))))
        self.assertIn("timestamp", df_ts.columns)

        # Forward-fill bounded to 2 hours: hours 1 and 2 receive 80.0, hour 3 remains NaN
        self.assertEqual(df_ts.loc[df_ts["hour_from_intime"] == 1, "heart_rate"].iloc[0], 80.0)
        self.assertEqual(df_ts.loc[df_ts["hour_from_intime"] == 2, "heart_rate"].iloc[0], 80.0)
        self.assertTrue(pd.isna(df_ts.loc[df_ts["hour_from_intime"] == 3, "heart_rate"].iloc[0]))
        self.assertEqual(df_ts.loc[df_ts["hour_from_intime"] == 4, "heart_rate"].iloc[0], 92.0)

    def test_strict_causal_boundary_blocks_future_leakage(self):
        """Verifies default bfill_limit=0 never propagates future measurements backward."""
        # SpO2 recorded only at hour 2, NOT at hour 0 or hour 1
        df_chart = pd.DataFrame([
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "heart_rate", "valuenum": 75.0},
            {"stay_id": 5001, "charttime": self.base_time + pd.Timedelta(hours=2), "item_name": "spo2", "valuenum": 88.0},
        ])
        df_lab = pd.DataFrame([
            {"subject_id": 1001, "charttime": self.base_time + pd.Timedelta(hours=2), "item_name": "pao2", "valuenum": 58.0},
        ])

        df_ts = self.extractor.build_hourly_timeseries(self.cohort, df_chart, df_lab, self.df_diag)

        # Hour 0 and 1 must NOT see future SpO2 (88.0) or PaO2 (58.0)
        self.assertTrue(pd.isna(df_ts.loc[df_ts["hour_from_intime"] == 0, "spo2"].iloc[0]))
        self.assertTrue(pd.isna(df_ts.loc[df_ts["hour_from_intime"] == 1, "pao2"].iloc[0]))
        self.assertEqual(df_ts.loc[df_ts["hour_from_intime"] == 2, "spo2"].iloc[0], 88.0)

    def test_coalesce_handles_missing_alternate_columns(self):
        """Verifies MAP, PEEP, and Tidal Volume coalesce safely when alternate columns do not exist."""
        df_chart = pd.DataFrame([
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "map_nbp", "valuenum": 74.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "peep_total", "valuenum": 10.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "tidal_volume_obs", "valuenum": 430.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "heart_rate", "valuenum": 80.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "respiratory_rate", "valuenum": 18.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "spo2", "valuenum": 95.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "fio2", "valuenum": 0.4},
        ])

        df_ts = self.extractor.build_hourly_timeseries(self.cohort, df_chart, pd.DataFrame(), self.df_diag)
        row0 = df_ts.loc[df_ts["hour_from_intime"] == 0].iloc[0]

        self.assertEqual(row0["mean_arterial_pressure"], 74.0)
        self.assertEqual(row0["peep"], 10.0)
        self.assertEqual(row0["tidal_volume"], 430.0)

    def test_alignment_integrates_with_schema_contract(self):
        """Verifies aligned timeseries passes schema contract validation."""
        df_chart = pd.DataFrame([
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "heart_rate", "valuenum": 82.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "respiratory_rate", "valuenum": 18.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "spo2", "valuenum": 96.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "fio2", "valuenum": 0.4},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "peep_set", "valuenum": 6.0},
            {"stay_id": 5001, "charttime": self.base_time, "item_name": "tidal_volume_set", "valuenum": 420.0},
        ])

        df_ts = self.extractor.build_hourly_timeseries(self.cohort, df_chart, pd.DataFrame(), self.df_diag)
        valid, report = validate_cohort_dataframe(df_ts, require_targets=False)

        self.assertTrue(valid, f"Schema validation failed: {report.get('errors')}")
        self.assertEqual(report["unique_stays"], 1)


if __name__ == "__main__":
    unittest.main()
