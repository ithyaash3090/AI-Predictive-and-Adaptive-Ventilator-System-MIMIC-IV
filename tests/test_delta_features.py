"""
Unit tests for causal 3-hour delta and slope feature generator (Task 4.7, Issue #100).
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
    add_delta_features,
    get_delta_feature_names,
)


class TestDeltaFeatures(unittest.TestCase):
    """Verify causal 3h SpO2 and FiO2 delta/slope calculations and stay isolation."""

    def test_spo2_and_fio2_deltas_and_stay_isolation(self):
        df = pd.DataFrame({
            "stay_id": [1, 1, 1, 1, 2, 2],
            "hour_from_intime": [0, 1, 2, 3, 0, 1],
            "spo2": [98.0, 96.0, 92.0, 90.0, 84.0, 88.0],
            "fio2": [0.30, 0.35, 0.45, 0.60, 0.70, 0.65],
        })
        out = add_delta_features(df, window_hours=3)

        # Initial hours (0, 1) within Stay 1 default cleanly to 0.0
        self.assertAlmostEqual(out.loc[0, "spo2_delta_3h"], 0.0, places=6)
        self.assertAlmostEqual(out.loc[1, "spo2_slope_3h"], 0.0, places=6)

        # Stay 1 hour 2: 92 - 98 = -6.0 over 2h -> slope = -3.0/hr
        self.assertAlmostEqual(out.loc[2, "spo2_delta_3h"], -6.0, places=6)
        self.assertAlmostEqual(out.loc[2, "spo2_slope_3h"], -3.0, places=6)
        self.assertAlmostEqual(out.loc[2, "fio2_delta_3h"], 0.15, places=6)
        self.assertAlmostEqual(out.loc[2, "fio2_slope_3h"], 0.075, places=6)

        # Stay 2 hour 0 and 1 must be completely isolated from Stay 1
        self.assertAlmostEqual(out.loc[4, "spo2_delta_3h"], 0.0, places=6)
        self.assertAlmostEqual(out.loc[5, "spo2_delta_3h"], 0.0, places=6)

    def test_unsorted_input_preserves_index_and_causal_order(self):
        df_shuffled = pd.DataFrame({
            "stay_id": [10, 10, 10],
            "hour_from_intime": [2, 0, 1],
            "spo2": [90.0, 96.0, 93.0],
            "fio2": [0.50, 0.30, 0.40],
        }, index=[50, 51, 52])

        out = add_delta_features(df_shuffled, window_hours=3)
        self.assertEqual(list(out.index), [50, 51, 52])
        self.assertAlmostEqual(out.loc[51, "spo2_delta_3h"], 0.0, places=6)
        self.assertAlmostEqual(out.loc[50, "spo2_delta_3h"], -6.0, places=6)
        self.assertAlmostEqual(out.loc[50, "spo2_slope_3h"], -3.0, places=6)

    def test_nan_handling_and_validation_guards(self):
        df = pd.DataFrame({
            "stay_id": [1, 1, 1],
            "hour_from_intime": [0, 1, 2],
            "spo2": [np.nan, 95.0, 92.0],
            "fio2": [0.40, np.nan, 0.50],
        })
        out = add_delta_features(df, window_hours=3, fill_value=0.0)
        self.assertAlmostEqual(out.loc[2, "spo2_delta_3h"], 0.0, places=6)
        self.assertAlmostEqual(out.loc[2, "fio2_delta_3h"], 0.10, places=6)

        names = get_delta_feature_names(["spo2", "fio2"], window_hours=3)
        self.assertEqual(names, ["spo2_delta_3h", "spo2_slope_3h", "fio2_delta_3h", "fio2_slope_3h"])
        for col in ("spo2", "fio2"):
            self.assertIn(col, DEFAULT_DELTA_COLUMNS)

        with self.assertRaises(ValueError):
            add_delta_features(df, window_hours=1)
        with self.assertRaises(KeyError):
            add_delta_features(pd.DataFrame({"spo2": [95.0]}))


if __name__ == "__main__":
    unittest.main()
