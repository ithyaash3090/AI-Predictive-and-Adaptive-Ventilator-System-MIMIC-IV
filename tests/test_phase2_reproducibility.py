"""
Phase 2 Milestone Verification & Reproducibility Tests (Task 7.12).
Validates deterministic GroupKFold CV metrics, zero patient/ICD leakage,
>95% specificity threshold calibration, and reproducible artifact serialization.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_models import run_multi_model_benchmark
from src.models.trainer import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    ModelArtifactManager,
    RespiratoryPredictorSuite,
    TrainingConfig,
    build_xgboost_classifier,
)


class TestPhase2Reproducibility(unittest.TestCase):
    """Verify Phase 2 reproducibility, leakage isolation, and artifact determinism."""

    def setUp(self):
        rng = np.random.default_rng(42)
        n_patients = 15
        rows_per_patient = 12
        subjects = np.repeat(np.arange(1, n_patients + 1), rows_per_patient)
        spo2 = rng.normal(94.0, 3.8, size=len(subjects))
        dp = rng.normal(13.0, 2.8, size=len(subjects))
        rr = rng.normal(20.0, 3.2, size=len(subjects))
        signal = (94.0 - spo2) + (dp - 13.0)
        y = (signal > 1.8).astype(int)

        self.df = pd.DataFrame({
            "subject_id": subjects,
            "stay_id": subjects * 100,
            "hour_from_intime": np.tile(np.arange(rows_per_patient), n_patients),
            "spo2": spo2,
            "driving_pressure": dp,
            "respiratory_rate": rr,
            "has_ards": np.zeros(len(subjects), dtype=int),
            "target_deterioration_lead": y,
        })

    def test_feature_pipeline_strips_all_forbidden_icd_and_id_columns(self):
        suite = RespiratoryPredictorSuite(
            config=TrainingConfig(target_column="target_deterioration_lead", random_state=42)
        )
        _, features = suite.prepare_features(self.df)
        for col in features:
            self.assertNotIn(col, FORBIDDEN_LEAKAGE_COLUMNS)
        self.assertNotIn("has_ards", features)
        self.assertNotIn("subject_id", features)

    def test_multi_model_benchmark_is_deterministic_with_fixed_seed(self):
        feature_cols = ["spo2", "driving_pressure", "respiratory_rate"]
        run_a = run_multi_model_benchmark(
            df=self.df,
            feature_cols=feature_cols,
            n_splits=5,
            target_specificity=0.95,
            random_state=42,
            save_models=False,
        )
        run_b = run_multi_model_benchmark(
            df=self.df,
            feature_cols=feature_cols,
            n_splits=5,
            target_specificity=0.95,
            random_state=42,
            save_models=False,
        )

        for model_name in ["Logistic Regression", "Random Forest", "LightGBM", "XGBoost"]:
            self.assertEqual(run_a[model_name]["auroc"], run_b[model_name]["auroc"])
            self.assertEqual(run_a[model_name]["auprc"], run_b[model_name]["auprc"])
            self.assertEqual(
                run_a[model_name]["calibrated_threshold"],
                run_b[model_name]["calibrated_threshold"],
            )
            self.assertGreaterEqual(run_a[model_name]["calibrated_specificity"], 0.95)

    def test_saved_artifact_predictions_match_live_estimator(self):
        feature_cols = ["spo2", "driving_pressure", "respiratory_rate"]
        X = self.df[feature_cols].to_numpy(dtype=float)
        y = self.df["target_deterioration_lead"].to_numpy(dtype=int)

        est = build_xgboost_classifier(n_estimators=50, max_depth=3, random_state=42).fit(X, y)
        live_probs = est.predict_proba(X)

        with tempfile.TemporaryDirectory() as tmp_dir:
            mgr = ModelArtifactManager(artifact_dir=tmp_dir)
            mgr.save_artifact(est, "XGBoost", feature_names=feature_cols, calibrated_threshold=0.8)
            loaded, _ = mgr.load_artifact("XGBoost", version="latest", expected_features=feature_cols)
            np.testing.assert_allclose(loaded.predict_proba(X), live_probs, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
