"""
Unit tests for prediction output schema and probability range verification.
Verifies scripts/verify_predictions.py across:
- Valid prediction CSV/JSON outputs (exit code 0)
- Out-of-range probabilities (< 0.0, > 1.0, NaN, Inf -> exit code 1)
- Missing identifier or prediction columns (exit code 1)
- Binary class invariant violations and patient ID completeness checks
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

from verify_predictions import (
    run_verify_predictions,
    verify_predictions_dataframe,
    verify_predictions_json,
)


class TestVerifyPredictions(unittest.TestCase):
    """Test suite for scripts/verify_predictions.py."""

    def setUp(self):
        self.valid_df = pd.DataFrame([
            {
                "subject_id": 1001,
                "stay_id": 2001,
                "hour_from_intime": 0,
                "target_deterioration_lead": 0,
                "predicted_risk_xgb": 0.12,
                "predicted_risk_rf": 0.15,
            },
            {
                "subject_id": 1001,
                "stay_id": 2001,
                "hour_from_intime": 1,
                "target_deterioration_lead": 1,
                "predicted_risk_xgb": 0.88,
                "predicted_risk_rf": 0.81,
            },
        ])

    def test_valid_outputs_pass_and_return_zero(self):
        """Verify valid prediction CSV and JSON pass all checks with exit code 0."""
        passed, checks = verify_predictions_dataframe(self.valid_df)
        self.assertTrue(passed)
        self.assertTrue(all(c["passed"] for c in checks))

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_p = Path(tmp_dir) / "preds.csv"
            json_p = Path(tmp_dir) / "preds.json"
            self.valid_df.to_csv(csv_p, index=False)
            json_p.write_text(json.dumps({"auroc": 0.93, "brier": 0.04}), encoding="utf-8")

            ret = run_verify_predictions(csv_path=csv_p, json_path=json_p)
            self.assertEqual(ret, 0)

    def test_out_of_range_nan_and_inf_probabilities_fail(self):
        """Verify probabilities outside [0, 1] or containing NaN/Inf fail with exit code 1."""
        # > 1.0
        bad_high = self.valid_df.copy()
        bad_high.loc[0, "predicted_risk_xgb"] = 1.05
        passed, _ = verify_predictions_dataframe(bad_high)
        self.assertFalse(passed)

        # < 0.0
        bad_low = self.valid_df.copy()
        bad_low.loc[1, "predicted_risk_rf"] = -0.02
        passed, _ = verify_predictions_dataframe(bad_low)
        self.assertFalse(passed)

        # NaN and Inf
        bad_nan = self.valid_df.copy()
        bad_nan.loc[0, "predicted_risk_xgb"] = np.nan
        bad_nan.loc[1, "predicted_risk_rf"] = np.inf
        passed, _ = verify_predictions_dataframe(bad_nan)
        self.assertFalse(passed)

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_p = Path(tmp_dir) / "bad_preds.csv"
            bad_high.to_csv(csv_p, index=False)
            ret = run_verify_predictions(csv_path=csv_p)
            self.assertEqual(ret, 1)

    def test_missing_columns_and_binary_invariant_failures(self):
        """Verify missing ID/prediction columns and non-binary targets fail validation."""
        # Missing subject_id
        missing_id = self.valid_df.drop(columns=["subject_id"])
        passed, _ = verify_predictions_dataframe(missing_id)
        self.assertFalse(passed)

        # Missing prediction columns
        no_preds = self.valid_df.drop(columns=["predicted_risk_xgb", "predicted_risk_rf"])
        passed, _ = verify_predictions_dataframe(no_preds)
        self.assertFalse(passed)

        # Null subject_id
        null_id = self.valid_df.copy()
        null_id.loc[0, "subject_id"] = np.nan
        passed, _ = verify_predictions_dataframe(null_id)
        self.assertFalse(passed)

        # Non-binary target value
        bad_target = self.valid_df.copy()
        bad_target.loc[0, "target_deterioration_lead"] = 2
        passed, _ = verify_predictions_dataframe(bad_target)
        self.assertFalse(passed)

    def test_verify_predictions_json_invalid(self):
        """Verify invalid JSON syntax is caught cleanly."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_json = Path(tmp_dir) / "bad.json"
            bad_json.write_text("{broken json", encoding="utf-8")
            ok, _ = verify_predictions_json(bad_json)
            self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
