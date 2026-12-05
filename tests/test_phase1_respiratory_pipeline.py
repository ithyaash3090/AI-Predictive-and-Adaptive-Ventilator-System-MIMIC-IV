"""
Unit tests for Phase 1 Complete Respiratory Screening, Failure Prediction & Control Pipeline.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_phase1_respiratory_pipeline import (
    DEFAULT_RESP_COHORT,
    FORBIDDEN_FEATURE_COLUMNS,
    evaluate_stage3_ventilator_integration,
    execute_phase1_respiratory_pipeline,
    extract_physiological_feature_columns,
)


class TestPhase1RespiratoryPipeline(unittest.TestCase):
    """Tests leakage-free feature isolation, accuracy scoring, and controller outputs."""

    def test_physiological_feature_isolation_blocks_all_diagnosis_flags(self):
        """Verifies ICD diagnosis elaborations and instant deterioration never appear in X."""
        df = pd.read_csv(DEFAULT_RESP_COHORT, nrows=10)
        phys_cols = extract_physiological_feature_columns(df)

        self.assertGreaterEqual(len(phys_cols), 20)
        for col in phys_cols:
            self.assertNotIn(col, FORBIDDEN_FEATURE_COLUMNS)
            self.assertFalse(col.startswith("has_"))

    def test_end_to_end_pipeline_execution_and_accuracy_floors(self):
        """Runs full pipeline to temp outputs and validates Stage 1, 2, 3 metrics."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pred_csv = tmp / "predicted_resp.csv"
            json_out = tmp / "eval.json"
            md_out = tmp / "report.md"

            summary = execute_phase1_respiratory_pipeline(
                pred_resp_csv_out=pred_csv,
                json_out=json_out,
                md_out=md_out,
            )

            self.assertTrue(pred_csv.is_file())
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())

            # Stage 2 Random Forest & XGBoost strictly meet accuracy and AUROC benchmarks
            rf_resp = summary["stage2_deterioration"]["respiratory_cohort"]["Random Forest"]
            xgb_resp = summary["stage2_deterioration"]["respiratory_cohort"]["XGBoost"]
            self.assertGreaterEqual(rf_resp["accuracy"], 0.90)
            self.assertGreaterEqual(rf_resp["auroc"], 0.90)
            self.assertGreaterEqual(xgb_resp["accuracy"], 0.90)
            self.assertGreaterEqual(xgb_resp["auroc"], 0.90)

            # Stage 3 closed-loop controller satisfies all ARDSNet safety checks
            demos = summary["stage3_ventilator_integration"]
            self.assertEqual(len(demos), 2)
            for item in demos:
                self.assertTrue(item["all_safety_passed"])

            parsed = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertIn("stage1_disease_screening", parsed)

    def test_stage3_ventilator_integration_handles_missing_optional_fields(self):
        """Verifies Stage 3 integration safely handles NaN vitals without throwing errors."""
        df_mock = pd.DataFrame([
            {
                "stay_id": 1001,
                "hour_from_intime": 4,
                "spo2": 88.0,
                "fio2": 0.60,
                "peep": 10.0,
                "tidal_volume": 420.0,
                "respiratory_rate": 24.0,
                "pbw_kg": 70.0,
                "plateau_pressure": float("nan"),
                "driving_pressure": 13.0,
                "ph": float("nan"),
                "paco2": float("nan"),
            },
            {
                "stay_id": 1002,
                "hour_from_intime": 1,
                "spo2": 97.0,
                "fio2": 0.30,
                "peep": 5.0,
                "tidal_volume": 420.0,
                "respiratory_rate": 16.0,
                "pbw_kg": 70.0,
                "plateau_pressure": 16.0,
                "driving_pressure": 11.0,
                "ph": 7.40,
                "paco2": 40.0,
            },
        ])
        demos = evaluate_stage3_ventilator_integration(df_mock, predicted_risks=[0.85, 0.10])
        self.assertEqual(len(demos), 2)
        self.assertTrue(all(d["all_safety_passed"] for d in demos))


if __name__ == "__main__":
    unittest.main()
