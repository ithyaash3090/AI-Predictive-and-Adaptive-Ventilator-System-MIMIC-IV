"""
Unit tests for Week 10 FastAPI REST endpoints (/api/patient/telemetry,
/api/recommendations), WebSocket /ws/telemetry broadcast endpoint, CORS,
and timing/error-handling middleware (Tasks 10.4, 10.8, 10.12 in src/web/app.py).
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


class TestWeek10FastAPIBackend(unittest.TestCase):
    """Verify Week 10 REST endpoints, WebSocket streaming, CORS, and middleware."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_patient_telemetry_endpoint_and_404(self):
        resp = self.client.get("/api/patient/telemetry")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("x-process-time-ms", resp.headers)
        data = resp.json()
        self.assertIn("stay_id", data)
        self.assertIn("demographics", data)
        self.assertIn("latest_telemetry", data)
        self.assertIn("timeseries", data)
        self.assertGreater(len(data["timeseries"]), 0)

        stay_id = data["stay_id"]
        resp_specific = self.client.get(f"/api/patient/telemetry?stay_id={stay_id}")
        self.assertEqual(resp_specific.status_code, 200)
        self.assertEqual(resp_specific.json()["stay_id"], stay_id)

        resp_missing = self.client.get("/api/patient/telemetry?stay_id=999999999")
        self.assertEqual(resp_missing.status_code, 404)

    def test_recommendations_get_and_post_endpoints(self):
        resp_get = self.client.get("/api/recommendations")
        self.assertEqual(resp_get.status_code, 200)
        payload = resp_get.json()
        self.assertIn("stay_id", payload)
        self.assertIn("recommendation", payload)
        self.assertIn("proposed_settings", payload["recommendation"])
        self.assertTrue(payload["recommendation"]["all_safety_passed"])

        resp_post = self.client.post(
            "/api/recommendations",
            json={
                "fio2": 0.45,
                "peep": 6.0,
                "tidal_volume_ml": 420.0,
                "respiratory_rate": 18,
                "spo2": 84.0,
                "driving_pressure": 13.0,
                "pbw_kg": 70.0,
                "predicted_risk": 0.65,
                "is_ards_or_copd": True,
            },
        )
        self.assertEqual(resp_post.status_code, 200)
        rec = resp_post.json()["recommendation"]
        self.assertGreater(rec["proposed_settings"]["fio2"], 0.45)
        self.assertTrue(rec["all_safety_passed"])

    def test_websocket_telemetry_stream_and_ping_pong(self):
        with self.client.websocket_connect("/ws/telemetry") as ws:
            initial = ws.receive_json()
            self.assertEqual(initial["type"], "telemetry_snapshot")
            self.assertIn("stay_id", initial)
            self.assertIn("latest_telemetry", initial)

            ws.send_json({"action": "ping"})
            pong = ws.receive_json()
            self.assertEqual(pong["type"], "pong")

            ws.send_json({"action": "snapshot", "stay_id": initial["stay_id"]})
            snap = ws.receive_json()
            self.assertEqual(snap["type"], "telemetry_snapshot")
            self.assertEqual(snap["stay_id"], initial["stay_id"])

    def test_cors_and_timing_headers_present(self):
        resp = self.client.get(
            "/api/patients",
            headers={"Origin": "http://localhost:3000"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("access-control-allow-origin"), "*")
        self.assertIn("x-process-time-ms", resp.headers)
        self.assertGreaterEqual(float(resp.headers["x-process-time-ms"]), 0.0)


if __name__ == "__main__":
    unittest.main()
