"""
Unit tests for Week 6 Gradient Boosting Classifiers and Specificity Threshold
Calibration (Tasks 6.4, 6.8, and 6.12 in src/models/trainer.py).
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
    EvaluationMetrics,
    FoldResult,
    ThresholdCalibrationResult,
    build_lightgbm_classifier,
    build_xgboost_classifier,
    calibrate_threshold_for_specificity,
    compute_scale_pos_weight,
    evaluate_lightgbm_groupkfold,
    evaluate_with_calibrated_threshold,
    evaluate_xgboost_groupkfold,
)


class TestWeek6GradientBoostingAndCalibration(unittest.TestCase):
    """Verify LightGBM early stopping, XGBoost scale_pos_weight, and >95% specificity calibration."""

    def setUp(self):
        rng = np.random.default_rng(42)
        n_patients = 15
        rows_per_patient = 16
        subjects = np.repeat(np.arange(1, n_patients + 1), rows_per_patient)
        spo2 = rng.normal(94.0, 4.0, size=len(subjects))
        dp = rng.normal(13.0, 3.0, size=len(subjects))
        rr = rng.normal(20.0, 3.5, size=len(subjects))

        # Inject realistic NaNs to verify tree models handle missingness natively
        spo2[::17] = np.nan
        dp[::23] = np.nan

        signal = (94.0 - np.nan_to_num(spo2, nan=94.0)) + (np.nan_to_num(dp, nan=13.0) - 13.0)
        # Keep positives imbalanced (~20%) so scale_pos_weight > 1.0
        y = (signal > 3.0).astype(int)

        self.df = pd.DataFrame({
            "subject_id": subjects,
            "stay_id": subjects * 100,
            "hour_from_intime": np.tile(np.arange(rows_per_patient), n_patients),
            "spo2": spo2,
            "driving_pressure": dp,
            "respiratory_rate": rr,
            "target_deterioration_lead": y,
        })
        self.feature_cols = ["spo2", "driving_pressure", "respiratory_rate"]

    def test_lightgbm_early_stopping_and_groupkfold_isolation(self):
        res = evaluate_lightgbm_groupkfold(
            self.df,
            self.feature_cols,
            estimator_factory=lambda: build_lightgbm_classifier(
                n_estimators=120,
                early_stopping_rounds=10,
                random_state=42,
            ),
            n_splits=5,
            early_stopping_rounds=10,
        )
        self.assertIsInstance(res["mean_metrics"], EvaluationMetrics)
        self.assertIsInstance(res["oof_metrics"], EvaluationMetrics)
        self.assertEqual(len(res["fold_results"]), 5)
        self.assertEqual(len(res["oof_probabilities"]), len(self.df))
        self.assertEqual(len(res["best_iterations"]), 5)
        self.assertTrue(
            np.all((res["oof_probabilities"] >= 0.0) & (res["oof_probabilities"] <= 1.0))
        )

        # At least one fold should use inner early stopping and record best_iteration_ <= 120
        recorded = [bi for bi in res["best_iterations"] if bi is not None]
        self.assertGreater(len(recorded), 0)
        for bi in recorded:
            self.assertGreaterEqual(bi, 1)
            self.assertLessEqual(bi, 120)

        seen_val = set()
        for fr in res["fold_results"]:
            self.assertIsInstance(fr, FoldResult)
            self.assertEqual(set(fr.train_subjects).intersection(set(fr.val_subjects)), set())
            seen_val.update(fr.val_subjects)
        self.assertEqual(seen_val, set(self.df["subject_id"].unique()))

    def test_compute_scale_pos_weight_and_edge_cases(self):
        y_imb = np.array([0, 0, 0, 0, 1])
        self.assertAlmostEqual(compute_scale_pos_weight(y_imb), 4.0, places=6)
        # Single-class arrays must fall back safely to 1.0
        self.assertEqual(compute_scale_pos_weight(np.zeros(5, dtype=int)), 1.0)
        self.assertEqual(compute_scale_pos_weight(np.ones(5, dtype=int)), 1.0)

    def test_xgboost_auto_scale_pos_weight_and_groupkfold(self):
        res = evaluate_xgboost_groupkfold(
            self.df,
            self.feature_cols,
            estimator_factory=lambda: build_xgboost_classifier(
                n_estimators=60,
                max_depth=3,
                random_state=42,
            ),
            n_splits=5,
        )
        self.assertIsInstance(res["mean_metrics"], EvaluationMetrics)
        self.assertEqual(len(res["fold_results"]), 5)
        self.assertEqual(len(res["fold_scale_pos_weights"]), 5)
        self.assertEqual(len(res["oof_probabilities"]), len(self.df))

        for fr, spw in zip(res["fold_results"], res["fold_scale_pos_weights"]):
            self.assertEqual(set(fr.train_subjects).intersection(set(fr.val_subjects)), set())
            expected_spw = compute_scale_pos_weight(
                self.df.iloc[fr.train_indices]["target_deterioration_lead"].to_numpy()
            )
            self.assertAlmostEqual(spw, expected_spw, places=6)
            self.assertGreater(spw, 1.0)

    def test_calibrate_threshold_for_specificity_achieves_95_percent(self):
        y_true = np.array([0] * 100 + [1] * 25)
        rng = np.random.default_rng(7)
        neg_probs = np.sort(rng.uniform(0.01, 0.72, size=100))
        pos_probs = rng.uniform(0.45, 0.98, size=25)
        y_prob = np.concatenate([neg_probs, pos_probs])

        cal = calibrate_threshold_for_specificity(
            y_true=y_true,
            y_prob=y_prob,
            target_specificity=0.95,
        )
        self.assertIsInstance(cal, ThresholdCalibrationResult)
        self.assertTrue(cal.target_met)
        self.assertGreaterEqual(cal.achieved_specificity, 0.95)
        self.assertLessEqual(cal.fpr, 0.05 + 1e-12)
        self.assertEqual(cal.true_negatives + cal.false_positives, 100)
        self.assertEqual(cal.true_positives + cal.false_negatives, 25)
        self.assertGreater(cal.sensitivity, 0.0)

        bundle = evaluate_with_calibrated_threshold(y_true, y_prob, target_specificity=0.95)
        self.assertGreaterEqual(bundle["metrics"].specificity, 0.95)
        self.assertAlmostEqual(
            bundle["metrics"].specificity,
            bundle["calibration"].achieved_specificity,
            places=6,
        )

    def test_calibrate_threshold_invalid_target_raises(self):
        with self.assertRaises(ValueError):
            calibrate_threshold_for_specificity(
                np.array([0, 1]),
                np.array([0.2, 0.8]),
                target_specificity=1.2,
            )


if __name__ == "__main__":
    unittest.main()
