"""
Unit tests for Week 4 Phase 2 Feature Pipeline, Composite Temporal Assembler,
and Feature Matrix Validation Guards (Tasks 4.4, 4.8, 4.12 in src/models/trainer.py).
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

from src.models.trainer import (
    FeatureTransformationPipeline,
    FeatureValidationReport,
    RespiratoryPredictorSuite,
    TemporalFeatureAssembler,
    assemble_temporal_features,
    validate_feature_matrix,
)


class TestFeatureMatrixValidator(unittest.TestCase):
    """Tests for Task 4.12: validate_feature_matrix and missing-rate/leakage guards."""

    def setUp(self):
        self.df = pd.DataFrame({
            "subject_id": [1, 1, 2, 2],
            "stay_id": [10, 10, 20, 20],
            "spo2": [96.0, 94.0, 92.0, 95.0],
            "fio2": [0.35, 0.40, 0.50, 0.40],
            "constant_col": [1.0, 1.0, 1.0, 1.0],
            "has_ards": [0, 0, 1, 1],
            "instant_deterioration": [0, 0, 1, 0],
        })

    def test_valid_features_pass_with_constant_warning(self):
        report = validate_feature_matrix(
            self.df,
            ["spo2", "fio2", "constant_col"],
            fail_on_constant=False,
            raise_on_error=True,
        )
        self.assertIsInstance(report, FeatureValidationReport)
        self.assertTrue(report.passed)
        self.assertEqual(report.constant_columns, ["constant_col"])
        self.assertEqual(report.checked_feature_count, 3)

    def test_rejects_forbidden_icd_and_target_leakage(self):
        with self.assertRaises(ValueError) as ctx:
            validate_feature_matrix(self.df, ["spo2", "has_ards"])
        self.assertIn("has_ards", str(ctx.exception))

        with self.assertRaises(ValueError):
            validate_feature_matrix(self.df, ["spo2", "instant_deterioration"])

    def test_rejects_infinite_values_and_excessive_missing_rate(self):
        bad_inf = self.df.copy()
        bad_inf.loc[1, "spo2"] = np.inf
        with self.assertRaises(ValueError) as ctx:
            validate_feature_matrix(bad_inf, ["spo2", "fio2"])
        self.assertIn("Infinite", str(ctx.exception))

        bad_miss = self.df.copy()
        bad_miss["mostly_nan"] = [np.nan, np.nan, np.nan, 1.0]  # 75% missing
        with self.assertRaises(ValueError) as ctx_miss:
            validate_feature_matrix(bad_miss, ["spo2", "mostly_nan"], max_missing_rate=0.50)
        self.assertIn("missing rate", str(ctx_miss.exception))

    def test_rejects_non_numeric_and_constant_when_strict(self):
        bad_str = self.df.copy()
        bad_str["label_txt"] = ["a", "b", "c", "d"]
        with self.assertRaises(ValueError):
            validate_feature_matrix(bad_str, ["spo2", "label_txt"])

        with self.assertRaises(ValueError):
            validate_feature_matrix(self.df, ["spo2", "constant_col"], fail_on_constant=True)


class TestTemporalFeatureAssembler(unittest.TestCase):
    """Tests for Task 4.8: causal stay-isolated temporal feature assembly."""

    def test_causal_rolling_and_deltas_do_not_bleed_across_stays(self):
        df = pd.DataFrame({
            "subject_id": [1, 1, 1, 2, 2],
            "stay_id": [101, 101, 101, 202, 202],
            "hour_from_intime": [0, 1, 2, 0, 1],
            "spo2": [98.0, 96.0, 92.0, 88.0, 90.0],
            "fio2": [0.30, 0.35, 0.45, 0.60, 0.55],
            "rox_index": [18.0, 15.0, 11.0, 6.0, 7.5],
            "driving_pressure": [10.0, 11.0, 13.0, 16.0, 15.0],
        })
        # Reverse row order to verify index alignment and sorting safety
        shuffled = df.iloc[::-1].copy()
        out = assemble_temporal_features(shuffled, window_hours=3)
        self.assertEqual(list(out.index), list(shuffled.index))

        # Stay 202 hour 0 must NOT include Stay 101 values in its rolling mean or delta
        s2_h0 = out[(out["stay_id"] == 202) & (out["hour_from_intime"] == 0)].iloc[0]
        self.assertAlmostEqual(s2_h0["spo2_roll3h_mean"], 88.0, places=5)
        self.assertAlmostEqual(s2_h0["spo2_delta_3h"], 0.0, places=5)

        # Stay 101 hour 2 rolling mean of [98, 96, 92] = 95.3333, lag-2 delta = 92 - 98 = -6.0
        s1_h2 = out[(out["stay_id"] == 101) & (out["hour_from_intime"] == 2)].iloc[0]
        self.assertAlmostEqual(s1_h2["spo2_roll3h_mean"], (98.0 + 96.0 + 92.0) / 3.0, places=4)
        self.assertAlmostEqual(s1_h2["spo2_delta_3h"], -6.0, places=5)
        self.assertAlmostEqual(s1_h2["spo2_slope_3h"], -3.0, places=5)


class TestFeatureTransformationPipeline(unittest.TestCase):
    """Tests for Task 4.4: FeatureTransformationPipeline and suite integration."""

    def setUp(self):
        self.train_df = pd.DataFrame({
            "subject_id": [1, 1, 1, 2, 2, 2],
            "stay_id": [11, 11, 11, 22, 22, 22],
            "hour_from_intime": [0, 1, 2, 0, 1, 2],
            "spo2": [97.0, 95.0, 94.0, 91.0, 89.0, 88.0],
            "fio2": [0.30, 0.35, 0.40, 0.50, 0.60, 0.65],
            "constant_zero": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "has_copd": [0, 0, 0, 1, 1, 1],
            "deterioration_next_4h": [0, 0, 0, 1, 1, 1],
        })

    def test_transform_before_fit_raises(self):
        pipe = FeatureTransformationPipeline()
        with self.assertRaises(RuntimeError):
            pipe.transform(self.train_df)

    def test_fit_transform_drops_constant_and_excludes_leakage(self):
        def add_ratio_step(df_in: pd.DataFrame) -> pd.DataFrame:
            df_out = df_in.copy()
            df_out["custom_sf_ratio"] = df_out["spo2"] / df_out["fio2"]
            return df_out

        pipe = TemporalFeatureAssembler(steps=[add_ratio_step], drop_constant=True)
        transformed_df, feature_cols = pipe.fit_transform(self.train_df)

        self.assertTrue(pipe.is_fitted_)
        self.assertIn("custom_sf_ratio", feature_cols)
        self.assertIn("spo2_roll3h_mean", feature_cols)
        self.assertIn("spo2_delta_3h", feature_cols)
        self.assertNotIn("constant_zero", feature_cols)
        self.assertNotIn("has_copd", feature_cols)
        self.assertNotIn("deterioration_next_4h", feature_cols)
        self.assertNotIn("subject_id", feature_cols)
        self.assertEqual(len(transformed_df), len(self.train_df))

        # Transform on held-out slice preserves identical feature list
        test_df, test_cols = pipe.transform(self.train_df.iloc[3:].copy())
        self.assertEqual(test_cols, feature_cols)
        self.assertEqual(len(test_df), 3)

    def test_suite_prepare_features_uses_pipeline(self):
        suite = RespiratoryPredictorSuite(feature_pipeline=TemporalFeatureAssembler(drop_constant=True))
        prepared, cols = suite.prepare_features(self.train_df)
        self.assertIn("spo2_roll3h_mean", cols)
        self.assertNotIn("has_copd", cols)
        self.assertEqual(suite.feature_names, cols)
        self.assertEqual(len(prepared), len(self.train_df))


if __name__ == "__main__":
    unittest.main()
