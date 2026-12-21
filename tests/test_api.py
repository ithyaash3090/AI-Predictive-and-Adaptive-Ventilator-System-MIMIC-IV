"""
Automated HTTP endpoint regression tests for the FastAPI clinical backend
(Week 10 Task 10.7 / Issue #249).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.web.app import app


class TestFastAPIEndpointsRegression(unittest.TestCase):
    """Regression suite for all HTTP endpoints and error statuses."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_root_dashboard_and_patients_endpoints(self):
        root_resp = self.client.get("/")
        self.assertEqual(root_resp.status_code, 200)
        self.assertIn("ICU VENTILATION MONITOR", root_resp.text)

        patients_resp = self.client.get("/api/patients")
        self.assertEqual(patients_resp.status_code, 200)
        pdata = patients_resp.json()
        self.assertIn("patients", pdata)
        self.assertGreater(pdata["total_count"], 0)
        first_stay_id = pdata["patients"][0]["stay_id"]

        stay_resp = self.client.get(f"/api/patient/{first_stay_id}")
        self.assertEqual(stay_resp.status_code, 200)
        sdata = stay_resp.json()
        self.assertIn("demographics", sdata)
        self.assertIn("timeseries", sdata)
        self.assertGreater(len(sdata["timeseries"]), 0)

        missing_resp = self.client.get("/api/patient/999999999")
        self.assertEqual(missing_resp.status_code, 404)

    def test_telemetry_recommendations_and_adaptive_recommend_endpoints(self):
        tel_resp = self.client.get("/api/patient/telemetry")
        self.assertEqual(tel_resp.status_code, 200)
        tdata = tel_resp.json()
        self.assertIn("latest_telemetry", tdata)
        self.assertIn("demographics", tdata)

        rec_get = self.client.get(f"/api/recommendations?stay_id={tdata['stay_id']}")
        self.assertEqual(rec_get.status_code, 200)
        self.assertTrue(rec_get.json()["recommendation"]["all_safety_passed"])

        rec_post = self.client.post(
            "/api/adaptive/recommend",
            json={
                "fio2": 0.45,
                "peep": 7.0,
                "tidal_volume_ml": 420.0,
                "respiratory_rate": 18,
                "spo2": 85.0,
                "driving_pressure": 13.0,
                "pbw_kg": 70.0,
                "predicted_risk": 0.72,
                "is_ards_or_copd": True,
            },
        )
        self.assertEqual(rec_post.status_code, 200)
        self.assertIn("recommendation", rec_post.json())

        # Invalid payload triggers 422 validation error
        bad_post = self.client.post("/api/adaptive/recommend", json={"fio2": 0.4})
        self.assertEqual(bad_post.status_code, 422)

    def test_benchmark_simulation_and_diagnosis_endpoints(self):
        bench_resp = self.client.get("/api/benchmark")
        self.assertEqual(bench_resp.status_code, 200)
        self.assertIsInstance(bench_resp.json(), dict)

        sim_resp = self.client.post("/api/simulation/run", json={"total_steps": 12})
        self.assertEqual(sim_resp.status_code, 200)
        sim_data = sim_resp.json()
        self.assertEqual(sim_data["total_steps"], 12)
        self.assertIn("summary", sim_data)

        diag_list = self.client.get("/api/diagnosis-patients")
        self.assertEqual(diag_list.status_code, 200)
        self.assertGreater(diag_list.json()["total_count"], 0)


if __name__ == "__main__":
    unittest.main()
