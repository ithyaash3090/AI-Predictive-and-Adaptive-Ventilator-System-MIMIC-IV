"""
Unit tests for exact time-to-deterioration regression, supervision mode API
enforcement, and wired dashboard button/chart controls.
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

from src.models.trainer import (
    PatientVentilatorTargetPredictor,
    compute_hours_to_deterioration_targets,
    infer_disease_phenotype_envelope,
    train_time_to_deterioration_regressor,
)
from src.web.app import app


class TestTimeToDeteriorationAndControls(unittest.TestCase):
    """Verify exact hours-to-deterioration predictor and wired UI/API controls."""

    def test_hours_to_deterioration_target_and_regressor(self):
        rng = np.random.default_rng(42)
        n_patients = 10
        rows_per_patient = 12
        subjects = np.repeat(np.arange(1, n_patients + 1), rows_per_patient)
        hours = np.tile(np.arange(rows_per_patient), n_patients)
        spo2 = rng.normal(94.0, 3.5, size=len(subjects))
        dp = rng.normal(13.0, 2.5, size=len(subjects))
        onset = (hours == 8).astype(int)

        df = pd.DataFrame({
            "subject_id": subjects,
            "stay_id": subjects * 100,
            "hour_from_intime": hours,
            "spo2": spo2,
            "driving_pressure": dp,
            "instant_deterioration": onset,
            "target_deterioration_lead": ((hours >= 4) & (hours <= 8)).astype(int),
        })
        targets = compute_hours_to_deterioration_targets(df, horizon_hours=12.0)
        self.assertAlmostEqual(targets[0], 8.0, places=5)
        self.assertAlmostEqual(targets[8], 0.0, places=5)

        res = train_time_to_deterioration_regressor(
            df,
            feature_cols=["spo2", "driving_pressure"],
            horizon_hours=12.0,
            n_splits=5,
            use_gpu=False,
        )
        self.assertEqual(len(res["oof_predicted_hours"]), len(df))
        self.assertGreaterEqual(res["mae_hours"], 0.0)

    def test_api_honors_supervision_mode_manual_vs_autonomous(self):
        client = TestClient(app)
        base_req = {
            "fio2": 0.45,
            "peep": 6.0,
            "tidal_volume_ml": 420.0,
            "respiratory_rate": 18,
            "spo2": 84.0,
            "driving_pressure": 13.0,
            "pbw_kg": 70.0,
            "predicted_risk": 0.35,
            "is_ards_or_copd": True,
        }

        manual_resp = client.post("/api/adaptive/recommend", json={**base_req, "supervision_mode": "MANUAL"})
        self.assertEqual(manual_resp.status_code, 200)
        mrec = manual_resp.json()["recommendation"]
        self.assertEqual(mrec["supervision_mode"], "MANUAL")
        self.assertEqual(mrec["setting_deltas"]["delta_fio2"], 0.0)
        self.assertEqual(mrec["setting_deltas"]["delta_peep"], 0.0)

        auto_resp = client.post("/api/adaptive/recommend", json={**base_req, "supervision_mode": "AUTONOMOUS"})
        self.assertEqual(auto_resp.status_code, 200)
        arec = auto_resp.json()["recommendation"]
        self.assertEqual(arec["supervision_mode"], "AUTONOMOUS")
        self.assertGreater(arec["setting_deltas"]["delta_fio2"], 0.0)
        self.assertFalse(arec["requires_clinician_approval"])

    def test_dashboard_controls_and_oxygen_axis_wired(self):
        html = (PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html").read_text(encoding="utf-8")
        js = (PROJECT_ROOT / "src" / "web" / "static" / "dashboard.js").read_text(encoding="utf-8")

        for handler in [
            "onModelSelectorChange(this.value)",
            "setSupervisionMode('AUTONOMOUS')",
            "setSupervisionMode('SUPERVISED')",
            "setSupervisionMode('MANUAL')",
            "pauseSimulationSandbox()",
            "resetSimulationSandbox()",
        ]:
            self.assertIn(handler, html)

        for fn_name in [
            "function setSupervisionMode",
            "function onModelSelectorChange",
            "function pauseSimulationSandbox",
            "function resetSimulationSandbox",
        ]:
            self.assertIn(fn_name, js)

        # Oxygenation axis min: 20 ensures FiO2 (21-100%) is never clipped off bottom
        self.assertIn("min: 20,", js)

    def test_disease_phenotype_envelopes_and_ml_target_predictor(self):
        ards_env = infer_disease_phenotype_envelope({"has_ards": True})
        copd_env = infer_disease_phenotype_envelope({"has_copd": True})
        std_env = infer_disease_phenotype_envelope({})

        self.assertEqual(ards_env["spo2_min"], 88.0)
        self.assertLess(ards_env["vt_kg_max"], std_env["vt_kg_max"])
        self.assertLess(copd_env["rr_max"], ards_env["rr_max"])
        self.assertGreater(std_env["spo2_min"], copd_env["spo2_min"])

        rng = np.random.default_rng(7)
        n = 120
        df = pd.DataFrame({
            "spo2": rng.uniform(86, 99, n),
            "driving_pressure": rng.uniform(9, 17, n),
            "plateau_pressure": rng.uniform(16, 28, n),
            "ph": rng.uniform(7.28, 7.45, n),
            "paco2": rng.uniform(34, 58, n),
            "pbw_kg": rng.uniform(55, 80, n),
            "predicted_risk_xgb": rng.uniform(0.05, 0.85, n),
            "has_ards": rng.integers(0, 2, n),
            "has_copd": rng.integers(0, 2, n),
            "has_pneumonia": rng.integers(0, 2, n),
            "has_sepsis": rng.integers(0, 2, n),
            "has_respiratory_failure": rng.integers(0, 2, n),
            "fio2": rng.uniform(0.30, 0.70, n),
            "peep": rng.uniform(5.0, 14.0, n),
            "tidal_volume": rng.uniform(350, 500, n),
            "respiratory_rate": rng.uniform(14, 24, n),
            "target_deterioration_lead": np.zeros(n, dtype=int),
            "instant_deterioration": np.zeros(n, dtype=int),
        })
        pred = PatientVentilatorTargetPredictor().fit_from_cohort(df)
        self.assertTrue(pred.is_fitted)
        targets = pred.predict_targets({"spo2": 89.0, "driving_pressure": 15.0, "pbw_kg": 70.0, "has_ards": 1})
        for key in ["fio2", "peep", "tidal_volume_ml", "respiratory_rate"]:
            self.assertIn(key, targets)

        client = TestClient(app)
        resp_copd = client.post("/api/adaptive/recommend", json={
            "fio2": 0.45, "peep": 6.0, "tidal_volume_ml": 420.0, "respiratory_rate": 18,
            "spo2": 90.0, "pbw_kg": 70.0, "predicted_risk": 0.30, "has_copd": True
        })
        resp_std = client.post("/api/adaptive/recommend", json={
            "fio2": 0.45, "peep": 6.0, "tidal_volume_ml": 420.0, "respiratory_rate": 18,
            "spo2": 90.0, "pbw_kg": 70.0, "predicted_risk": 0.30
        })
        self.assertNotEqual(
            resp_copd.json()["recommendation"]["phenotype_envelope"]["phenotype"],
            resp_std.json()["recommendation"]["phenotype_envelope"]["phenotype"],
        )
        self.assertIsNotNone(resp_copd.json()["recommendation"]["ml_predicted_settings"])

    def test_disease_classification_sorting_and_specialty_envelopes(self):
        client = TestClient(app)
        resp = client.get("/api/patients")
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()

        self.assertIn("classifications", payload)
        self.assertIn("grouped_patients", payload)
        self.assertTrue(payload["ventilated_only"])
        self.assertGreater(payload["total_count"], 0)
        for p in payload["patients"]:
            self.assertTrue(p["is_ventilated"])
            self.assertGreaterEqual(p["vent_hours"], 1)
        all_resp = client.get("/api/patients?ventilated_only=false")
        self.assertEqual(all_resp.status_code, 200)
        self.assertGreater(all_resp.json()["total_count"], payload["total_count"])

        cats = {c["category"]: c for c in payload["classifications"]}
        for expected_cat in ("Pulmonology", "Oncology", "Post-Surgery", "Cardiology", "Neurology", "Sepsis"):
            self.assertIn(expected_cat, cats)
            self.assertGreater(cats[expected_cat]["count"], 0)

        # Verify every classification group is sorted strictly High -> Low risk
        for cat, group_rows in payload["grouped_patients"].items():
            risks = [float(r["max_risk"]) for r in group_rows]
            self.assertEqual(risks, sorted(risks, reverse=True), f"{cat} not sorted high-to-low")

        # Verify ?category=Oncology returns only Oncology stays sorted High -> Low risk
        onco_resp = client.get("/api/patients?category=Oncology")
        self.assertEqual(onco_resp.status_code, 200)
        onco_patients = onco_resp.json()["patients"]
        self.assertGreater(len(onco_patients), 0)
        for row in onco_patients:
            self.assertIn("Oncology", row["disease_categories"])
        onco_risks = [float(r["max_risk"]) for r in onco_patients]
        self.assertEqual(onco_risks, sorted(onco_risks, reverse=True))

        # Verify specialty-distinct physiological envelopes
        neuro_env = infer_disease_phenotype_envelope({"primary_category": "Neurology"})
        onco_env = infer_disease_phenotype_envelope({"primary_category": "Oncology"})
        cardio_env = infer_disease_phenotype_envelope({"primary_category": "Cardiology"})
        postop_env = infer_disease_phenotype_envelope({"primary_category": "Post-Surgery"})
        sepsis_env = infer_disease_phenotype_envelope({"primary_category": "Sepsis"})

        self.assertGreater(neuro_env["map_min"], onco_env["map_min"])
        self.assertLess(onco_env["driving_pressure_limit"], neuro_env["driving_pressure_limit"])
        self.assertLess(cardio_env["peep_max"], sepsis_env["peep_max"])
        self.assertLess(postop_env["fio2_warn"], sepsis_env["fio2_warn"])

        html = (PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html").read_text(encoding="utf-8")
        js = (PROJECT_ROOT / "src" / "web" / "static" / "dashboard.js").read_text(encoding="utf-8")
        self.assertIn('id="patient-category-filter"', html)
        self.assertIn("onPatientCategoryChange", js)
        self.assertIn("sortPatientsHighToLow", js)


if __name__ == "__main__":
    unittest.main()
