"""
Unit tests for full cohort out-of-fold prediction generation.
Verifies scripts/generate_predictions.py across:
- End-to-end GroupKFold prediction generation on synthetic multi-patient cohorts
- Exact row count preservation and [0, 1] probability bounds
- Patient grouping integrity (zero subject_id cross-fold leakage)
- Validation guards for row mismatch, out-of-range probabilities, and leaky folds
- CSV persistence via run_generate_predictions
"""

from __future__ import annotations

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

from generate_predictions import (
    generate_oof_predictions_dataframe,
    run_generate_predictions,
    validate_prediction_dataframe,
)


class TestGeneratePredictions(unittest.TestCase):
    """Test suite for scripts/generate_predictions.py."""

    def setUp(self):
        rng = np.random.default_rng(42)
        rows = []
        # 6 distinct patients, 6 hours each -> 36 rows
        for subj in range(1, 7):
            stay = 100 + subj
            for h in range(6):
                det = 1 if (subj % 2 == 0 and h >= 4) else 0
                rows.append({
                    "subject_id": subj,
                    "stay_id": stay,
                    "hour_from_intime": h,
                    "heart_rate": 80.0 + 20.0 * det + float(rng.normal(0, 2)),
                    "respiratory_rate": 18.0 + 8.0 * det + float(rng.normal(0, 1)),
                    "spo2": 97.0 - 7.0 * det + float(rng.normal(0, 0.5)),
                    "mean_arterial_pressure": 78.0 - 10.0 * det,
                    "fio2": 0.35 + 0.30 * det,
                    "peep": 5.0 + 5.0 * det,
                    "driving_pressure": 10.0 + 6.0 * det,
                    "sf_ratio": (97.0 - 7.0 * det) / (0.35 + 0.30 * det),
                    "rox_index": 12.0 - 6.0 * det,
                    "tidal_volume": 450.0,
                    "target_deterioration_lead": det,
                })
        self.synthetic_df = pd.DataFrame(rows)

    def test_end_to_end_oof_prediction_generation(self):
        """Verify zero-leakage GroupKFold OOF generation across all 4 models on synthetic cohort."""
        df_pred, summary = generate_oof_predictions_dataframe(
            self.synthetic_df,
            n_splits=3,
            models=["logreg", "rf", "lgbm", "xgb"],
        )

        self.assertEqual(len(df_pred), len(self.synthetic_df))
        self.assertEqual(summary["rows"], len(self.synthetic_df))
        self.assertEqual(summary["n_splits"], 3)
        self.assertEqual(summary["unique_patients"], 6)

        for col in ("predicted_risk_logreg", "predicted_risk_rf", "predicted_risk_lgbm", "predicted_risk_xgb"):
            self.assertIn(col, df_pred.columns)
            self.assertFalse(df_pred[col].isna().any())
            self.assertTrue(((df_pred[col] >= 0.0) & (df_pred[col] <= 1.0)).all())

        # Every subject_id must appear in exactly 1 validation fold
        self.assertTrue((df_pred.groupby("subject_id")["cv_fold"].nunique() == 1).all())

    def test_validation_guards_catch_corrupted_outputs(self):
        """Verify validate_prediction_dataframe rejects row mismatch, out-of-bounds probs, and leakage."""
        df_pred, _ = generate_oof_predictions_dataframe(
            self.synthetic_df,
            n_splits=3,
            models=["logreg"],
        )

        # 1. Row count mismatch
        with self.assertRaises(ValueError):
            validate_prediction_dataframe(self.synthetic_df, df_pred.iloc[:-1], ["predicted_risk_logreg"])

        # 2. Out-of-bounds probability (> 1.0)
        bad_prob = df_pred.copy()
        bad_prob.loc[0, "predicted_risk_logreg"] = 1.25
        with self.assertRaises(ValueError):
            validate_prediction_dataframe(self.synthetic_df, bad_prob, ["predicted_risk_logreg"])

        # 3. Patient fold leakage (same subject in 2 folds)
        bad_fold = df_pred.copy()
        bad_fold.loc[0, "cv_fold"] = 99
        with self.assertRaises(ValueError):
            validate_prediction_dataframe(self.synthetic_df, bad_fold, ["predicted_risk_logreg"])

    def test_run_generate_predictions_persists_csv(self):
        """Verify CLI pipeline function writes aligned predictions CSV cleanly."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            in_csv = Path(tmp_dir) / "cohort.csv"
            out_csv = Path(tmp_dir) / "cohort_with_preds.csv"
            self.synthetic_df.to_csv(in_csv, index=False)

            ret = run_generate_predictions(
                cohort_path=in_csv,
                output_csv=out_csv,
                n_splits=3,
                models=["logreg", "xgb"],
            )
            self.assertEqual(ret, 0)
            self.assertTrue(out_csv.is_file())
            df_loaded = pd.read_csv(out_csv)
            self.assertEqual(len(df_loaded), len(self.synthetic_df))
            self.assertIn("predicted_risk_xgb", df_loaded.columns)


if __name__ == "__main__":
    unittest.main()
