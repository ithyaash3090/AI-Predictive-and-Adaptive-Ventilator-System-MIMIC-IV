"""
Unit tests for Week 5 GroupKFold Evaluation Harness, Logistic Regression (L2)
Baseline, and Balanced Random Forest Baseline (Tasks 5.4, 5.8, 5.12 in src/models/trainer.py).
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
    RespiratoryPredictorSuite,
    build_logistic_baseline,
    build_random_forest_baseline,
    evaluate_model_groupkfold,
)


class TestWeek5BaselineModels(unittest.TestCase):
    """Verify GroupKFold harness, L2 Logistic Regression, and balanced Random Forest."""

    def setUp(self):
        rng = np.random.default_rng(42)
        n_patients = 10
        rows_per_patient = 12
        subjects = np.repeat(np.arange(1, n_patients + 1), rows_per_patient)
        spo2 = rng.normal(94.0, 4.0, size=len(subjects))
        dp = rng.normal(13.0, 3.0, size=len(subjects))
        # Inject realistic NaNs to verify fold-isolated median imputation
        spo2[::15] = np.nan
        dp[::19] = np.nan

        signal = (94.0 - np.nan_to_num(spo2, nan=94.0)) + (np.nan_to_num(dp, nan=13.0) - 13.0)
        y = (signal > 1.2).astype(int)

        self.df = pd.DataFrame({
            "subject_id": subjects,
            "stay_id": subjects * 100,
            "hour_from_intime": np.tile(np.arange(rows_per_patient), n_patients),
            "spo2": spo2,
            "driving_pressure": dp,
            "respiratory_rate": rng.normal(20.0, 3.5, size=len(subjects)),
            "target_deterioration_lead": y,
        })
        self.feature_cols = ["spo2", "driving_pressure", "respiratory_rate"]

    def test_logistic_baseline_handles_nans_and_exposes_weights(self):
        model = build_logistic_baseline(C=0.5, class_weight="balanced", random_state=42)
        X = self.df[self.feature_cols].to_numpy(dtype=float)
        y = self.df["target_deterioration_lead"].to_numpy(dtype=int)

        model.fit(X, y)
        probs = model.predict_proba(X)
        self.assertEqual(probs.shape, (len(y), 2))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(y)), atol=1e-5)

        weights = model.get_feature_importances()
        self.assertIsNotNone(weights)
        self.assertEqual(len(weights), len(self.feature_cols))

        clf = model.estimator.named_steps["classifier"]
        self.assertEqual(clf.C, 0.5)
        if hasattr(clf, "penalty"):
            self.assertEqual(clf.penalty, "l2")
        self.assertEqual(clf.class_weight, "balanced")

    def test_random_forest_baseline_balanced_subsample_and_importances(self):
        model = build_random_forest_baseline(n_estimators=50, max_depth=6, random_state=42)
        X = self.df[self.feature_cols].to_numpy(dtype=float)
        y = self.df["target_deterioration_lead"].to_numpy(dtype=int)

        model.fit(X, y)
        probs = model.predict_proba(X)
        self.assertEqual(probs.shape, (len(y), 2))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(y)), atol=1e-5)

        importances = model.get_feature_importances()
        self.assertIsNotNone(importances)
        self.assertEqual(len(importances), len(self.feature_cols))
        self.assertAlmostEqual(float(importances.sum()), 1.0, places=5)

        clf = model.estimator.named_steps["classifier"]
        self.assertEqual(clf.class_weight, "balanced_subsample")

    def test_evaluate_model_groupkfold_enforces_zero_patient_overlap(self):
        res_lr = evaluate_model_groupkfold(
            self.df,
            self.feature_cols,
            estimator_factory=lambda: build_logistic_baseline(random_state=42),
            n_splits=5,
        )
        self.assertIsInstance(res_lr["mean_metrics"], EvaluationMetrics)
        self.assertIsInstance(res_lr["oof_metrics"], EvaluationMetrics)
        self.assertEqual(len(res_lr["fold_results"]), 5)
        self.assertEqual(len(res_lr["oof_probabilities"]), len(self.df))
        self.assertTrue(np.all((res_lr["oof_probabilities"] >= 0.0) & (res_lr["oof_probabilities"] <= 1.0)))

        seen_val = set()
        for fr in res_lr["fold_results"]:
            self.assertIsInstance(fr, FoldResult)
            self.assertEqual(set(fr.train_subjects).intersection(set(fr.val_subjects)), set())
            seen_val.update(fr.val_subjects)
        self.assertEqual(seen_val, set(self.df["subject_id"].unique()))

    def test_evaluate_model_groupkfold_rejects_invalid_columns_and_suite_defaults(self):
        with self.assertRaises(ValueError):
            evaluate_model_groupkfold(
                self.df,
                self.feature_cols,
                estimator_factory=build_logistic_baseline,
                target_col="nonexistent_target",
            )

        suite = RespiratoryPredictorSuite()
        suite.build_default_estimators()
        self.assertIn("Logistic Regression", suite.list_estimators())
        self.assertIn("Random Forest", suite.list_estimators())


if __name__ == "__main__":
    unittest.main()
