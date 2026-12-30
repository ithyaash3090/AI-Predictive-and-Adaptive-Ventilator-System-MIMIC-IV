"""Regression checks for the passive, retrospective airflow sandbox."""

import math
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.adaptive.airflow import solve_breath
from src.adaptive.patient_airflow import condition_axes, estimate_mechanics, simulate_observation
from src.data.ventilator_events import pair_observations
from src.web.app import app


def icd(code, version=10):
    return {"icd_code": code, "icd_version": version}


EVENT = {
    "tidal_ml": 450, "breaths_min": 20, "inspiration_s": 1.0,
    "spontaneous_breaths_min": 0, "plateau_pressure": 17, "total_peep": 7,
    "peak_pressure": 23, "peep": 5, "charttime": "2125-01-01 10:00:00",
}


class TestPassiveAirflow(unittest.TestCase):
    def test_flow_integral_and_volume_conservation(self):
        for pattern in ("constant", "pressure"):
            for compliance, resistance, rate in [(20, 6, 12), (50, 8, 20), (70, 25, 35)]:
                with self.subTest(pattern=pattern, compliance=compliance):
                    breath = solve_breath(450, rate, 0.9, compliance, resistance, pattern=pattern)
                    wave = breath.waveform()
                    times = np.array(wave["time_s"])
                    flow = np.array(wave["flow_l_min"]) / 60
                    self.assertTrue(np.isfinite(flow).all())
                    self.assertAlmostEqual(times[-1], 60 / rate, places=5)
                    self.assertAlmostEqual(max(wave["volume_ml"]), 450, places=3)
                    self.assertAlmostEqual(wave["volume_ml"][-1], 0.0, places=4)
                    # Integrate densely, independently of the rendering sample grid.
                    for dt, phase, expected in (
                        (0.9, breath.inspiration, 0.45),
                        (60 / rate - 0.9, breath.expiration, -0.45),
                    ):
                        t = np.linspace(0, dt, 5001)
                        _, q, _ = phase(t)
                        integral = ((q[1:] + q[:-1]) * np.diff(t) / 2).sum()
                        self.assertAlmostEqual(integral, expected, places=5)

    def test_analytic_limit_for_equal_time_constants(self):
        # Equal compartments reduce to one R-C circuit at the inlet.
        for pattern in ("pressure", "constant"):
            breath = solve_breath(500, 20, 1, 50, 10, pattern=pattern, fast_share=0.5, slow_multiplier=1)
            self.assertAlmostEqual(breath.auto_peep, 10 / math.expm1(2 / 0.5))
            self.assertAlmostEqual(breath.expiration(0)[1], -(10 + breath.auto_peep) / 10)
            if pattern == "constant":
                self.assertAlmostEqual(breath.inspiration(1)[2], 10 + breath.auto_peep + 5)
            else:
                self.assertAlmostEqual(breath.inspiration(1)[1] / breath.inspiration(0)[1], math.exp(-2))

    def test_flow_depends_on_time_and_volume(self):
        a = solve_breath(400, 20, 1, 50, 8)
        b = solve_breath(400, 20, 0.5, 50, 8)
        self.assertAlmostEqual(a.inspiration(0.1)[1], 0.4)
        self.assertAlmostEqual(b.inspiration(0.1)[1], 0.8)
        self.assertGreater(a.auto_peep, b.auto_peep)
        for ti in [0, 3, 4, math.nan]:
            with self.assertRaises(ValueError):
                solve_breath(400, 20, ti, 50, 8)

    def test_multiple_conditions_change_each_axis_once(self):
        codes = [icd("J44.9"), icd("J45"), icd("496", 9), icd("486", 9), icd("I10")]
        result = simulate_observation(EVENT, codes, "pressure", 0.25)
        scenario = result["scenario"]
        self.assertEqual(result["condition_axes"]["resistance"], ["COPD", "Asthma"])
        self.assertEqual(result["condition_axes"]["compliance"], ["Pneumonia"])
        self.assertEqual(scenario["resistance"], 10)
        self.assertEqual(scenario["compliance_ml"], 45 * 0.75)
        self.assertLess(scenario["waveform"]["tidal_volume_ml"], 450)
        self.assertEqual(scenario["waveform"]["peak_pressure_above_peep"],
                         result["baseline"]["peak_pressure_above_peep"])
        self.assertEqual(result, simulate_observation(EVENT, codes[::-1], "pressure", 0.25))
        fixed = simulate_observation(EVENT, codes, "constant", 0.25)
        self.assertEqual(fixed["scenario"]["waveform"]["tidal_volume_ml"], 450)
        self.assertGreater(fixed["scenario"]["waveform"]["peak_pressure_above_peep"],
                           fixed["baseline"]["peak_pressure_above_peep"])

    def test_single_condition_and_unmapped_codes(self):
        self.assertEqual(condition_axes([icd("J80")]), {"resistance": [], "compliance": ["ARDS"]})
        history = dict(icd("V153", 9), title="Personal history of irradiation, presenting hazards to health")
        for codes in ([history, icd("I10")], []):
            self.assertIsNone(simulate_observation(EVENT, codes, "pressure", 0.25)["scenario"])
        self.assertIsNone(simulate_observation(EVENT, [icd("J80")], "constant", 0)["scenario"])

    def test_mechanics_provenance(self):
        self.assertEqual(estimate_mechanics(EVENT)["compliance_ml"], 45)
        for override in [{"spontaneous_breaths_min": 10}, {"peak_pressure": 12}, {"total_peep": 0}]:
            self.assertEqual(estimate_mechanics({**EVENT, **override})["compliance_source"], "assumed")
        variable = dict(EVENT, flow_type="Variable", charted_flow_l_min=30)
        self.assertEqual(estimate_mechanics(variable)["resistance_source"], "assumed")
        fixed = dict(variable, flow_type="Fixed", flow_shape="Sq.")
        self.assertAlmostEqual(estimate_mechanics(fixed)["resistance"], 12)

    def test_observation_pairing_filters_unusable_data(self):
        rows = []
        for stay, hour, vt, unit, warning in [
            (1, 0, 420, "mL", 0), (1, 1, 585573, "mL", 0),
            (2, 0, 460, "mL", 0), (1, 2, 400, "L", 0), (1, 3, 400, "mL", 1),
        ]:
            rows.append([stay, hour, hour, 224685, vt, unit, "", warning])
        for hour in range(4):
            rows.append([1, hour, hour, 224690, 20, "insp/min", "", 0])
        frame = pd.DataFrame(rows, columns=[
            "stay_id", "charttime", "storetime", "itemid", "valuenum", "valueuom", "value", "warning",
        ])
        pairs = pair_observations(frame)
        self.assertEqual(list(pairs), [1])
        self.assertEqual(len(pairs[1]), 1)
        self.assertEqual(pairs[1][0]["tidal_ml"], 420)
        self.assertIn("assumed", estimate_mechanics(pairs[1][0])["inspiration_source"])

    def test_stay_endpoint_selected_observation_and_errors(self):
        client = TestClient(app)
        row = client.get("/api/patients").json()["patients"][0]
        sid = row["stay_id"]
        url = f"/api/simulation/airflow/{sid}"
        second = dict(EVENT, tidal_ml=530, charttime="2125-01-01 11:00:00")
        with patch("src.web.app.load_ventilator_events", return_value={sid: [EVENT, second]}):
            data = client.get(url, params={"sample": 1, "pattern": "constant"}).json()
            self.assertEqual(data["stay_id"], sid)
            self.assertEqual(data["observation"]["charttime"], second["charttime"])
            self.assertEqual(data["baseline"]["tidal_volume_ml"], 530)
            self.assertEqual(data["condition_axes"], row["airflow_conditions"])
            self.assertTrue(data["simulation_only"])
            self.assertEqual(client.get(url + "?sample=2").status_code, 404)
            self.assertEqual(client.get(url + "?change=2").status_code, 422)
            self.assertEqual(client.get(url + "?pattern=unsupported").status_code, 422)
        with patch("src.web.app.load_ventilator_events", return_value={}):
            self.assertEqual(client.get(url).status_code, 422)
        self.assertEqual(client.get("/api/simulation/airflow/-1").status_code, 404)
