"""
Unit tests for cross-validation fold score logger.
Verifies scripts/log_cv_scores.py across:
- FoldResult and EvaluationMetrics ingestion
- Mean +/- std aggregation across AUROC, AUPRC, F1, Sensitivity, Specificity, and Brier
- Multi-model side-by-side comparison and JSON/CSV schema export
- Edge-case handling (single fold, NaN metrics, empty inputs, invalid types)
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
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from log_cv_scores import (
    TARGET_METRICS,
    aggregate_model_cv_scores,
    build_cv_log_payload,
    format_cv_summary,
    save_cv_scores,
)
from src.models.trainer import EvaluationMetrics, FoldResult


class TestLogCvScores(unittest.TestCase):
    """Test suite for scripts/log_cv_scores.py."""

    def _make_fold_result(self, fold_idx: int, auroc: float, auprc: float, f1: float) -> FoldResult:
        metrics = EvaluationMetrics(
            auroc=auroc,
            auprc=auprc,
            f1=f1,
            sensitivity=0.75 + 0.01 * fold_idx,
            specificity=0.95 - 0.01 * fold_idx,
            brier=0.05 + 0.005 * fold_idx,
        )
        return FoldResult(
            fold_index=fold_idx,
            train_indices=np.array([0, 1, 2]),
            val_indices=np.array([3, 4]),
            train_subjects=[10, 11],
            val_subjects=[12],
            metrics=metrics,
        )

    def test_fold_result_aggregation_mean_and_std(self):
        """Verify exact mean and sample std (ddof=1) across FoldResult objects."""
        folds = [
            self._make_fold_result(0, auroc=0.90, auprc=0.80, f1=0.70),
            self._make_fold_result(1, auroc=0.94, auprc=0.84, f1=0.74),
            self._make_fold_result(2, auroc=0.92, auprc=0.82, f1=0.72),
        ]
        agg = aggregate_model_cv_scores("xgboost", folds)

        self.assertEqual(agg["n_folds"], 3)
        self.assertAlmostEqual(agg["aggregate"]["auroc"]["mean"], 0.92, places=6)
        self.assertAlmostEqual(agg["aggregate"]["auroc"]["std"], 0.02, places=6)
        self.assertAlmostEqual(agg["aggregate"]["auprc"]["mean"], 0.82, places=6)
        self.assertAlmostEqual(agg["aggregate"]["f1"]["mean"], 0.72, places=6)
        self.assertEqual(agg["folds"][0]["val_size"], 2)
        self.assertEqual(agg["folds"][0]["train_subjects_count"], 2)

    def test_multi_model_json_schema_and_csv_export(self):
        """Verify multi-model side-by-side comparison, JSON schema, and CSV persistence."""
        xgb_folds = [
            self._make_fold_result(0, auroc=0.93, auprc=0.81, f1=0.75),
            self._make_fold_result(1, auroc=0.95, auprc=0.83, f1=0.77),
        ]
        rf_evals = [
            EvaluationMetrics(auroc=0.88, auprc=0.72, f1=0.68, sensitivity=0.70, specificity=0.92, brier=0.07),
            EvaluationMetrics(auroc=0.90, auprc=0.74, f1=0.70, sensitivity=0.72, specificity=0.94, brier=0.06),
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            j_path = Path(tmp_dir) / "cv_scores.json"
            c_path = Path(tmp_dir) / "cv_scores_per_fold.csv"
            payload = save_cv_scores(
                {"xgboost": xgb_folds, "random_forest": rf_evals},
                json_path=j_path,
                csv_path=c_path,
                metadata={"cv": "PatientGroupKFold-5"},
            )

            self.assertTrue(j_path.is_file())
            self.assertTrue(c_path.is_file())

            loaded = json.loads(j_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["metrics_tracked"], list(TARGET_METRICS))
            self.assertEqual(len(loaded["comparison"]), 2)
            self.assertIn("xgboost", loaded["models"])
            self.assertIn("random_forest", loaded["models"])

            df_csv = pd.read_csv(c_path)
            self.assertEqual(len(df_csv), 4)
            self.assertEqual(set(df_csv["model"]), {"xgboost", "random_forest"})

            summary_str = format_cv_summary(loaded)
            self.assertIn("xgboost", summary_str)
            self.assertIn("random_forest", summary_str)

    def test_edge_cases_single_fold_nan_and_invalid_inputs(self):
        """Verify single-fold std=0.0, NaN handling, and validation errors."""
        # Single fold with a NaN metric
        single_fold = [{"fold_index": 0, "auroc": 0.91, "auprc": float("nan"), "f1": 0.70}]
        agg = aggregate_model_cv_scores("lightgbm", single_fold)
        self.assertEqual(agg["n_folds"], 1)
        self.assertAlmostEqual(agg["aggregate"]["auroc"]["std"], 0.0, places=6)
        self.assertIsNone(agg["aggregate"]["auprc"]["mean"])
        self.assertIsNone(agg["folds"][0]["auprc"])

        # Empty folds or empty model mapping
        with self.assertRaises(ValueError):
            aggregate_model_cv_scores("empty", [])
        with self.assertRaises(ValueError):
            build_cv_log_payload({})
        with self.assertRaises(TypeError):
            aggregate_model_cv_scores("bad_type", ["not_a_fold"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
