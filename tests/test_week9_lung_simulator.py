"""
Unit tests for Week 9 2-Compartment Lung Mechanics, Berggren Shunt Coupling,
and Closed-Loop Simulation Benchmark (Tasks 9.4, 9.8, and 9.12).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_simulation import run_closed_loop_benchmark
from src.adaptive.controller import VentilatorSettings
from src.adaptive.simulator import (
    PatientLungState,
    RespiratorySimulator,
    TwoCompartmentMechanics,
    compute_berggren_shunt_gas_exchange,
    compute_two_compartment_mechanics,
)


class TestWeek9LungSimulator(unittest.TestCase):
    """Verify 2-compartment mechanics, Berggren shunt coupling, and benchmark."""

    def setUp(self):
        self.patient = PatientLungState(
            compliance_ml_cmh2o=35.0,
            airway_resistance=10.0,
            shunt_fraction_base=0.25,
            dead_space_ml=150.0,
            pbw_kg=70.0,
        )
        self.settings = VentilatorSettings(
            fio2=0.50,
            peep=8.0,
            tidal_volume_ml=420.0,
            respiratory_rate=18,
        )

    def test_two_compartment_mechanics_physics_and_volume_conservation(self):
        mech = compute_two_compartment_mechanics(self.settings, self.patient)
        self.assertIsInstance(mech, TwoCompartmentMechanics)
        self.assertAlmostEqual(mech.vt_fast_ml + mech.vt_slow_ml, self.settings.tidal_volume_ml, delta=0.5)
        self.assertGreater(mech.tau_slow_s, mech.tau_fast_s)
        self.assertGreater(mech.plateau_pressure, self.settings.peep + mech.driving_pressure - 0.1)
        self.assertGreater(mech.peak_insp_pressure, mech.plateau_pressure)
        self.assertIn("auto_peep", mech.to_dict())

        with self.assertRaises(ValueError):
            compute_two_compartment_mechanics(self.settings, self.patient, fast_compliance_share=0.95)

    def test_berggren_shunt_coupling_and_peep_recruitment_response(self):
        gas_low_peep = compute_berggren_shunt_gas_exchange(
            fio2=0.50, peep=5.0, paco2=40.0, patient=self.patient
        )
        gas_high_peep = compute_berggren_shunt_gas_exchange(
            fio2=0.50, peep=12.0, paco2=40.0, patient=self.patient
        )
        self.assertLess(gas_high_peep["effective_shunt"], gas_low_peep["effective_shunt"])
        self.assertGreater(gas_high_peep["ca_o2"], gas_low_peep["ca_o2"])
        self.assertGreaterEqual(gas_high_peep["spo2"], gas_low_peep["spo2"])

        # Higher FiO2 improves PAO2 and Cc'O2
        gas_high_fio2 = compute_berggren_shunt_gas_exchange(
            fio2=0.90, peep=8.0, paco2=40.0, patient=self.patient
        )
        self.assertGreater(gas_high_fio2["p_alv_o2"], gas_low_peep["p_alv_o2"])
        self.assertGreater(gas_high_fio2["cc_prime_o2"], gas_low_peep["cc_prime_o2"])

    def test_simulator_mechanics_and_closed_loop_benchmark_json(self):
        sim = RespiratorySimulator(patient_state=self.patient)
        step_out = sim.calculate_mechanics_and_gas_exchange(self.settings, self.patient)
        for key in [
            "plateau_pressure",
            "driving_pressure",
            "auto_peep",
            "fast_compartment_vt_ml",
            "slow_compartment_vt_ml",
            "ca_o2",
            "spo2",
            "pao2",
        ]:
            self.assertIn(key, step_out)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_json = Path(tmp_dir) / "sim_results.json"
            res = run_closed_loop_benchmark(
                scenario="acute_lung_injury",
                total_steps=24,
                output_json=out_json,
                quiet=True,
            )
            self.assertTrue(out_json.is_file())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["total_steps"], 24)
            s_fix = res["summary"]["fixed_strategy"]
            s_ada = res["summary"]["adaptive_strategy"]
            self.assertLessEqual(s_ada["hours_in_hypoxemia"], s_fix["hours_in_hypoxemia"])
            self.assertLessEqual(s_ada["hours_in_high_driving_pressure"], s_fix["hours_in_high_driving_pressure"])


if __name__ == "__main__":
    unittest.main()
