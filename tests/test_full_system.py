"""
Automated End-to-End Full System Integration Test (Week 11 Task 11.3).
Exercises feature preparation, GroupKFold model evaluation, ARDSNet bounded
controller, 2-compartment lung simulator, and FastAPI REST/WebSocket stack.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.controller import BoundedAdaptiveVentilatorController, VentilatorSettings
from src.adaptive.simulator import RespiratorySimulator
from src.models.trainer import (
    RespiratoryPredictorSuite,
    TrainingConfig,
    build_logistic_baseline,
    calibrate_threshold_for_specificity,
    evaluate_model_groupkfold,
)
from src.web.app import app


class TestFullSystemIntegration(unittest.TestCase):
    """End-to-end integration test across modeling, control, simulation, and API."""

    def test_extractor_to_trainer_to_controller_to_simulator_to_api(self):
        # 1. Synthetic hourly ICU cohort following extractor schema
        rng = np.random.default_rng(42)
        n_patients = 10
        rows_per_patient = 12
        subjects = np.repeat(np.arange(1, n_patients + 1), rows_per_patient)
        spo2 = rng.normal(94.0, 3.8, size=len(subjects))
        dp = rng.normal(13.0, 2.5, size=len(subjects))
        rr = rng.normal(20.0, 3.0, size=len(subjects))
        y = ((94.0 - spo2) + (dp - 13.0) > 2.0).astype(int)

        df = pd.DataFrame({
            "subject_id": subjects,
            "stay_id": subjects * 100,
            "hour_from_intime": np.tile(np.arange(rows_per_patient), n_patients),
            "spo2": spo2,
            "driving_pressure": dp,
            "respiratory_rate": rr,
            "target_deterioration_lead": y,
        })

        # 2. Feature preparation, GroupKFold evaluation & specificity calibration
        suite = RespiratoryPredictorSuite(
            config=TrainingConfig(target_column="target_deterioration_lead", random_state=42)
        )
        prepared_df, feature_cols = suite.prepare_features(df)
        eval_res = evaluate_model_groupkfold(
            df=prepared_df,
            feature_cols=feature_cols,
            estimator_factory=lambda: build_logistic_baseline(random_state=42),
            n_splits=5,
        )
        cal = calibrate_threshold_for_specificity(
            y_true=prepared_df["target_deterioration_lead"].to_numpy(),
            y_prob=eval_res["oof_probabilities"],
            target_specificity=0.95,
        )
        self.assertGreaterEqual(cal.achieved_specificity, 0.95)

        # 3. Closed-loop simulator + bounded adaptive controller
        sim = RespiratorySimulator()
        sim_res = sim.run_comparative_simulation(scenario="acute_lung_injury", total_steps=12)
        self.assertEqual(sim_res["total_steps"], 12)
        self.assertLessEqual(
            sim_res["summary"]["adaptive_strategy"]["hours_in_hypoxemia"],
            sim_res["summary"]["fixed_strategy"]["hours_in_hypoxemia"],
        )

        ctrl = BoundedAdaptiveVentilatorController()
        rec = ctrl.evaluate_and_recommend(
            current_settings=VentilatorSettings(0.40, 6.0, 420.0, 16),
            patient_vitals={"spo2": 85.0, "plateau_pressure": 24.0, "driving_pressure": 13.0},
            pbw_kg=70.0,
            predicted_risk=float(eval_res["oof_probabilities"][0]),
            is_ards_or_copd=True,
        )
        self.assertTrue(rec.all_safety_passed)

        # 4. FastAPI REST + WebSocket integration
        client = TestClient(app)
        resp = client.get("/api/patient/telemetry")
        self.assertEqual(resp.status_code, 200)
        with client.websocket_connect("/ws/telemetry") as ws:
            frame = ws.receive_json()
            self.assertEqual(frame["type"], "telemetry_snapshot")


if __name__ == "__main__":
    unittest.main()
