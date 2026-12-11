"""
Unit tests for comparative multi-model benchmark executor (Task 7.4 in scripts/train_models.py).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_models import execute_benchmark_pipeline, run_multi_model_benchmark


class TestTrainModelsBenchmark(unittest.TestCase):
    """Verify multi-model GroupKFold benchmark execution and JSON output schema."""

    def setUp(self):
        rng = np.random.default_rng(42)
        n_patients = 12
        rows_per_patient = 14
        subjects = np.repeat(np.arange(1, n_patients + 1), rows_per_patient)
        spo2 = rng.normal(94.0, 4.0, size=len(subjects))
        dp = rng.normal(13.0, 3.0, size=len(subjects))
        rr = rng.normal(20.0, 3.5, size=len(subjects))
        signal = (94.0 - spo2) + (dp - 13.0)
        y = (signal > 2.0).astype(int)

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

    def test_run_multi_model_benchmark_covers_all_four_models(self):
        res = run_multi_model_benchmark(
            df=self.df,
            feature_cols=self.feature_cols,
            n_splits=5,
            target_specificity=0.95,
            random_state=42,
            save_models=False,
        )
        for model_name in ["Logistic Regression", "Random Forest", "LightGBM", "XGBoost"]:
            self.assertIn(model_name, res)
            m = res[model_name]
            for key in [
                "auroc",
                "auroc_std",
                "auprc",
                "auprc_std",
                "sensitivity",
                "specificity",
                "brier",
                "calibrated_threshold",
                "calibrated_specificity",
                "roc_curve",
                "pr_curve",
            ]:
                self.assertIn(key, m)
            self.assertGreaterEqual(m["auroc"], 0.0)
            self.assertLessEqual(m["auroc"], 1.0)
            self.assertGreater(len(m["roc_curve"]["fpr"]), 1)

        self.assertIn("top_features", res)
        self.assertGreaterEqual(len(res["top_features"]), 3)
        self.assertEqual(res["metadata"]["n_patients"], 12)

    def test_execute_benchmark_pipeline_writes_json_and_versioned_models(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            csv_path = tmp_path / "cohort.csv"
            out_json = tmp_path / "benchmark_results.json"
            models_dir = tmp_path / "models"
            self.df.to_csv(csv_path, index=False)

            results = execute_benchmark_pipeline(
                cohort_path=csv_path,
                output_json=out_json,
                models_dir=models_dir,
                save_models=True,
                n_splits=5,
                quiet=True,
            )
            self.assertTrue(out_json.is_file())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("XGBoost", loaded)
            self.assertEqual(loaded["XGBoost"]["auroc"], results["XGBoost"]["auroc"])
            self.assertTrue((models_dir / "manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
