"""
Unit tests for OOF prediction aggregator and persistence helper.
Verifies scripts/save_predictions.py across:
- OOF alignment by row index (both fold-tuple and full-array inputs)
- Deterministic sorting by (stay_id, hour_from_intime)
- Missing row / NaN rejection
- Out-of-range probability rejection (< 0 or > 1)
- Aligned CSV and JSON artifact export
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

from save_predictions import aggregate_oof_predictions, save_prediction_artifacts


class TestSavePredictions(unittest.TestCase):
    """Test suite for aggregate_oof_predictions and save_prediction_artifacts."""

    def setUp(self):
        # Intentionally unsorted cohort to verify deterministic sorting by (stay_id, hour_from_intime)
        self.cohort = pd.DataFrame([
            {"subject_id": 2, "stay_id": 200, "hour_from_intime": 1, "target_deterioration_lead": 1},
            {"subject_id": 1, "stay_id": 100, "hour_from_intime": 2, "target_deterioration_lead": 0},
            {"subject_id": 2, "stay_id": 200, "hour_from_intime": 0, "target_deterioration_lead": 0},
            {"subject_id": 1, "stay_id": 100, "hour_from_intime": 0, "target_deterioration_lead": 0},
        ])

    def test_oof_alignment_and_deterministic_sorting(self):
        """Verify multi-model OOF alignment from fold tuples and arrays, sorted by (stay_id, hour)."""
        # Model A via per-fold (val_idx, val_probs) tuples
        model_a_folds = [
            (np.array([0, 2]), np.array([0.85, 0.20])),
            (np.array([1, 3]), np.array([0.15, 0.05])),
        ]
        # Model B via full array
        model_b_arr = np.array([0.90, 0.10, 0.25, 0.02])

        df_pred = aggregate_oof_predictions(
            self.cohort,
            {"xgb": model_a_folds, "logreg": model_b_arr},
        )

        # Expected deterministic order: (100, 0), (100, 2), (200, 0), (200, 1)
        expected_pairs = [(100, 0), (100, 2), (200, 0), (200, 1)]
        actual_pairs = list(zip(df_pred["stay_id"], df_pred["hour_from_intime"]))
        self.assertEqual(actual_pairs, expected_pairs)

        # Verify aligned probabilities followed row (100, 0) [orig idx 3] -> xgb=0.05, logreg=0.02
        self.assertAlmostEqual(df_pred.loc[0, "pred_prob_xgb"], 0.05, places=6)
        self.assertAlmostEqual(df_pred.loc[0, "pred_prob_logreg"], 0.02, places=6)
        # Verify row (200, 1) [orig idx 0] -> xgb=0.85, logreg=0.90
        self.assertAlmostEqual(df_pred.loc[3, "pred_prob_xgb"], 0.85, places=6)
        self.assertAlmostEqual(df_pred.loc[3, "pred_prob_logreg"], 0.90, places=6)

    def test_missing_rows_and_nan_rejected(self):
        """Verify ValueError is raised when OOF predictions omit rows or contain NaN."""
        # Fold tuples missing row index 3
        incomplete_folds = [
            (np.array([0, 2]), np.array([0.80, 0.20])),
            (np.array([1]), np.array([0.15])),
        ]
        with self.assertRaises(ValueError):
            aggregate_oof_predictions(self.cohort, {"xgb": incomplete_folds})

        # Array containing NaN
        with self.assertRaises(ValueError):
            aggregate_oof_predictions(self.cohort, {"xgb": np.array([0.1, np.nan, 0.3, 0.4])})

    def test_out_of_range_probability_rejected(self):
        """Verify probabilities outside [0.0, 1.0] raise ValueError."""
        with self.assertRaises(ValueError):
            aggregate_oof_predictions(self.cohort, {"xgb": np.array([0.1, 1.05, 0.3, 0.4])})

        with self.assertRaises(ValueError):
            aggregate_oof_predictions(self.cohort, {"xgb": np.array([-0.01, 0.2, 0.3, 0.4])})

    def test_csv_and_json_artifact_export(self):
        """Verify save_prediction_artifacts writes valid sorted CSV and JSON summary."""
        df_pred = aggregate_oof_predictions(
            self.cohort,
            {"xgb": np.array([0.85, 0.15, 0.20, 0.05])},
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_out = Path(tmp_dir) / "preds.csv"
            json_out = Path(tmp_dir) / "preds_summary.json"
            summary = save_prediction_artifacts(
                df_pred,
                csv_path=csv_out,
                json_path=json_out,
                metadata={"cv_folds": 5},
            )

            self.assertTrue(csv_out.is_file())
            self.assertTrue(json_out.is_file())
            self.assertEqual(summary["rows"], 4)
            self.assertEqual(summary["unique_stays"], 2)

            df_read = pd.read_csv(csv_out)
            self.assertEqual(len(df_read), 4)
            self.assertIn("pred_prob_xgb", df_read.columns)

            payload = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(payload["metadata"]["cv_folds"], 5)
            self.assertIn("pred_prob_xgb", payload["model_statistics"])


if __name__ == "__main__":
    unittest.main()
