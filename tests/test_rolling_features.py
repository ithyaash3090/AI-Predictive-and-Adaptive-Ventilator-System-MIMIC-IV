"""
Unit tests for strictly causal rolling mean and standard deviation feature generator.
Verifies src/features/rolling.py across:
- Exact numerical output for 3-hour rolling mean and std
- Causal ordering (no future timestamp leakage even on unsorted input)
- Multi-stay isolation (no cross-stay leakage)
- Configurable window_hours and min_periods
- Clean NaN handling and short stays (1-hour stay, all-NaN stay)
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

from src.features.rolling import (
    DEFAULT_ROLLING_COLUMNS,
    generate_rolling_features,
    get_rolling_feature_names,
)


class TestRollingFeatures(unittest.TestCase):
    """Test suite for causal rolling mean and standard deviation generation."""

    def test_exact_numerical_output_and_multi_stay_isolation(self):
        """Verify exact 3-hour rolling mean/std and zero cross-stay leakage."""
        df = pd.DataFrame({
            "stay_id": [1, 1, 1, 1, 2, 2],
            "hour_from_intime": [0, 1, 2, 3, 0, 1],
            "spo2": [90.0, 92.0, 94.0, 98.0, 80.0, 84.0],
        })

        out = generate_rolling_features(df, columns=["spo2"], window_hours=3, min_periods=1)

        # Stay 1:
        # h=0: [90] -> mean=90.0, std=0.0
        # h=1: [90, 92] -> mean=91.0, std=std([90,92], ddof=1)=sqrt(2)
        # h=2: [90, 92, 94] -> mean=92.0, std=2.0
        # h=3: [92, 94, 98] -> mean=94.6667, std=std([92,94,98], ddof=1)
        self.assertAlmostEqual(out.loc[0, "spo2_roll3h_mean"], 90.0, places=6)
        self.assertAlmostEqual(out.loc[0, "spo2_roll3h_std"], 0.0, places=6)

        self.assertAlmostEqual(out.loc[1, "spo2_roll3h_mean"], 91.0, places=6)
        self.assertAlmostEqual(out.loc[1, "spo2_roll3h_std"], np.std([90.0, 92.0], ddof=1), places=6)

        self.assertAlmostEqual(out.loc[2, "spo2_roll3h_mean"], 92.0, places=6)
        self.assertAlmostEqual(out.loc[2, "spo2_roll3h_std"], 2.0, places=6)

        self.assertAlmostEqual(out.loc[3, "spo2_roll3h_mean"], np.mean([92.0, 94.0, 98.0]), places=6)
        self.assertAlmostEqual(out.loc[3, "spo2_roll3h_std"], np.std([92.0, 94.0, 98.0], ddof=1), places=6)

        # Stay 2 must be completely isolated from Stay 1 (h=0 -> mean=80.0, NOT avg with 94/98)
        self.assertAlmostEqual(out.loc[4, "spo2_roll3h_mean"], 80.0, places=6)
        self.assertAlmostEqual(out.loc[4, "spo2_roll3h_std"], 0.0, places=6)
        self.assertAlmostEqual(out.loc[5, "spo2_roll3h_mean"], 82.0, places=6)
        self.assertAlmostEqual(out.loc[5, "spo2_roll3h_std"], np.std([80.0, 84.0], ddof=1), places=6)

    def test_causal_ordering_on_unsorted_input(self):
        """Verify rolling windows respect hour_from_intime order even if input rows are shuffled."""
        df_unsorted = pd.DataFrame({
            "stay_id": [10, 10, 10],
            "hour_from_intime": [2, 0, 1],
            "heart_rate": [120.0, 60.0, 90.0],
        }, index=[100, 101, 102])

        out = generate_rolling_features(df_unsorted, columns=["heart_rate"], window_hours=3, min_periods=1)

        # Row index 101 is hour 0 (val=60): causal mean = 60.0 (must NOT include hour 1 or 2)
        self.assertAlmostEqual(out.loc[101, "heart_rate_roll3h_mean"], 60.0, places=6)
        # Row index 102 is hour 1 (val=90): causal mean of [60, 90] = 75.0
        self.assertAlmostEqual(out.loc[102, "heart_rate_roll3h_mean"], 75.0, places=6)
        # Row index 100 is hour 2 (val=120): causal mean of [60, 90, 120] = 90.0
        self.assertAlmostEqual(out.loc[100, "heart_rate_roll3h_mean"], 90.0, places=6)

    def test_configurable_window_and_min_periods(self):
        """Verify custom window_hours and min_periods behavior and naming."""
        df = pd.DataFrame({
            "stay_id": [1, 1, 1, 1],
            "hour_from_intime": [0, 1, 2, 3],
            "respiratory_rate": [16.0, 18.0, 20.0, 22.0],
        })
        out = generate_rolling_features(
            df, columns=["respiratory_rate"], window_hours=2, min_periods=2
        )
        self.assertIn("respiratory_rate_roll2h_mean", out.columns)
        self.assertIn("respiratory_rate_roll2h_std", out.columns)
        self.assertTrue(np.isnan(out.loc[0, "respiratory_rate_roll2h_mean"]))
        self.assertAlmostEqual(out.loc[1, "respiratory_rate_roll2h_mean"], 17.0, places=6)
        self.assertAlmostEqual(out.loc[3, "respiratory_rate_roll2h_mean"], 21.0, places=6)

    def test_nan_handling_and_short_stays(self):
        """Verify NaNs and 1-row stays are handled cleanly without errors or leakage."""
        df = pd.DataFrame({
            "stay_id": [1, 1, 1, 2, 3],
            "hour_from_intime": [0, 1, 2, 0, 0],
            "pf_ratio": [np.nan, 200.0, np.nan, 300.0, np.nan],
        })
        out = generate_rolling_features(df, columns=["pf_ratio"], window_hours=3, min_periods=1)

        # Stay 1, h=0: all NaN -> mean NaN, std NaN
        self.assertTrue(np.isnan(out.loc[0, "pf_ratio_roll3h_mean"]))
        self.assertTrue(np.isnan(out.loc[0, "pf_ratio_roll3h_std"]))
        # Stay 1, h=1: [NaN, 200] -> mean 200.0, std 0.0
        self.assertAlmostEqual(out.loc[1, "pf_ratio_roll3h_mean"], 200.0, places=6)
        self.assertAlmostEqual(out.loc[1, "pf_ratio_roll3h_std"], 0.0, places=6)
        # Stay 2 (1-row stay): mean 300.0, std 0.0
        self.assertAlmostEqual(out.loc[3, "pf_ratio_roll3h_mean"], 300.0, places=6)
        self.assertAlmostEqual(out.loc[3, "pf_ratio_roll3h_std"], 0.0, places=6)
        # Stay 3 (1-row all-NaN stay): mean NaN, std NaN
        self.assertTrue(np.isnan(out.loc[4, "pf_ratio_roll3h_mean"]))
        self.assertTrue(np.isnan(out.loc[4, "pf_ratio_roll3h_std"]))

    def test_helper_names_and_validation_errors(self):
        """Verify get_rolling_feature_names and invalid parameter guards."""
        names = get_rolling_feature_names(DEFAULT_ROLLING_COLUMNS, window_hours=3)
        self.assertEqual(len(names), 12)
        self.assertIn("driving_pressure_roll3h_mean", names)
        self.assertIn("driving_pressure_roll3h_std", names)

        df = pd.DataFrame({"stay_id": [1], "spo2": [98.0]})
        with self.assertRaises(ValueError):
            generate_rolling_features(df, window_hours=0)
        with self.assertRaises(ValueError):
            generate_rolling_features(df, min_periods=0)
        with self.assertRaises(KeyError):
            generate_rolling_features(pd.DataFrame({"spo2": [98.0]}))


if __name__ == "__main__":
    unittest.main()
