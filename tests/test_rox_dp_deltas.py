"""
Unit tests for causal ROX Index and Driving Pressure delta/slope calculations (Task 4.11, Issue #104).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.deltas import (
    DEFAULT_DELTA_COLUMNS,
    ROX_DP_DELTA_COLUMNS,
    add_delta_features,
    add_rox_and_driving_pressure_deltas,
    get_delta_feature_names,
)


class TestRoxAndDrivingPressureDeltas(unittest.TestCase):
    """Verify ROX Index and Driving Pressure causal 3h deltas, NaN handling, and stay isolation."""

    def test_rox_and_driving_pressure_deltas_and_slopes(self):
        df = pd.DataFrame({
            "stay_id": [10, 10, 10, 20, 20],
            "hour_from_intime": [0, 1, 2, 0, 1],
            "spo2": [96.0, 94.0, 92.0, 95.0, 96.0],
            "fio2": [0.40, 0.45, 0.50, 0.35, 0.35],
            "rox_index": [14.0, 11.0, 8.0, 18.0, 19.0],
            "driving_pressure": [11.0, 13.0, 16.0, 10.0, 10.5],
        })
        out = add_rox_and_driving_pressure_deltas(df, window_hours=3)

        # Stay 10 hour 2: rox 8 - 14 = -6.0 (slope -3.0/hr), dp 16 - 11 = +5.0 (slope +2.5/hr)
        self.assertAlmostEqual(out.loc[2, "rox_index_delta_3h"], -6.0, places=6)
        self.assertAlmostEqual(out.loc[2, "rox_index_slope_3h"], -3.0, places=6)
        self.assertAlmostEqual(out.loc[2, "driving_pressure_delta_3h"], 5.0, places=6)
        self.assertAlmostEqual(out.loc[2, "driving_pressure_slope_3h"], 2.5, places=6)

        # Stay 20 isolated from Stay 10
        self.assertAlmostEqual(out.loc[3, "rox_index_delta_3h"], 0.0, places=6)
        self.assertAlmostEqual(out.loc[4, "driving_pressure_delta_3h"], 0.0, places=6)

        # Default add_delta_features includes all 4 signals
        full_out = add_delta_features(df, window_hours=3)
        for name in get_delta_feature_names(DEFAULT_DELTA_COLUMNS, window_hours=3):
            self.assertIn(name, full_out.columns)
        self.assertEqual(ROX_DP_DELTA_COLUMNS, ("rox_index", "driving_pressure"))

    def test_missing_driving_pressure_non_ventilated_hours_handled_cleanly(self):
        df = pd.DataFrame({
            "stay_id": [1, 1, 1, 1],
            "hour_from_intime": [0, 1, 2, 3],
            "rox_index": [16.0, 15.0, 12.0, 9.0],
            "driving_pressure": [np.nan, np.nan, 12.0, 15.0],
        })
        out = add_rox_and_driving_pressure_deltas(df, window_hours=3, fill_value=0.0)
        self.assertAlmostEqual(out.loc[2, "driving_pressure_delta_3h"], 0.0, places=6)
        self.assertAlmostEqual(out.loc[3, "driving_pressure_delta_3h"], 0.0, places=6)
        self.assertAlmostEqual(out.loc[3, "rox_index_delta_3h"], -6.0, places=6)
        self.assertAlmostEqual(out.loc[3, "rox_index_slope_3h"], -3.0, places=6)


if __name__ == "__main__":
    unittest.main()
