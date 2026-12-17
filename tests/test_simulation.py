"""
End-to-end deterministic 24-hour closed-loop physiological simulation
reproducibility tests across Normal, ARDS, and COPD profiles.

Assigned for Week 9 Task 9.11 (Issue #231) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import copy
import json
import random
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.controller import (
    BoundedAdaptiveVentilatorController,
    SafetyConstraints,
    VentilatorSettings,
)
from src.adaptive.simulator import PatientLungState, RespiratorySimulator


def _run_profile_24h_closed_loop(
    patient_template: PatientLungState,
    is_ards_or_copd: bool,
    predicted_risk: float,
    seed: int = 42,
    total_steps: int = 24,
) -> Dict[str, Any]:
    """
    Execute a seeded 24-hour Fixed vs AI-Adaptive closed-loop simulation
    for a given physiological PatientLungState profile.
    """
    random.seed(seed)
    np.random.seed(seed)

    sim = RespiratorySimulator()
    controller = BoundedAdaptiveVentilatorController(SafetyConstraints())
    constraints = controller.constraints

    fixed_settings = VentilatorSettings(
        fio2=0.35,
        peep=5.0,
        tidal_volume_ml=480.0,
        respiratory_rate=16,
        mode="VCV",
    )
    adaptive_settings = VentilatorSettings(
        fio2=0.35,
        peep=5.0,
        tidal_volume_ml=480.0,
        respiratory_rate=16,
        mode="VCV",
    )

    patient_fixed = copy.deepcopy(patient_template)
    patient_adaptive = copy.deepcopy(patient_template)

    fixed_history: List[Dict[str, Any]] = []
    adaptive_history: List[Dict[str, Any]] = []

    for step in range(total_steps):
        fixed_vitals = sim.calculate_mechanics_and_gas_exchange(fixed_settings, patient_fixed)
        fixed_history.append({
            "step": step,
            "settings": asdict(fixed_settings),
            "vitals": fixed_vitals,
        })

        adaptive_vitals = sim.calculate_mechanics_and_gas_exchange(adaptive_settings, patient_adaptive)
        rec = controller.evaluate_and_recommend(
            current_settings=adaptive_settings,
            patient_vitals=adaptive_vitals,
            pbw_kg=patient_adaptive.pbw_kg,
            predicted_risk=predicted_risk,
            is_ards_or_copd=is_ards_or_copd,
        )
        adaptive_history.append({
            "step": step,
            "settings": asdict(adaptive_settings),
            "vitals": adaptive_vitals,
            "recommendation": asdict(rec),
        })

        # Enforce bounded transitions onto next hour's ventilator settings
        prop = rec.proposed_settings
        if not rec.all_safety_passed:
            raise AssertionError(
                f"Safety violation at step {step}: checks={rec.safety_checks}"
            )
        if prop["vt_per_kg_pbw"] < constraints.min_vt_per_kg or prop["vt_per_kg_pbw"] > constraints.max_vt_per_kg:
            raise AssertionError(f"Vt/PBW out of bounds at step {step}: {prop['vt_per_kg_pbw']}")

        adaptive_settings = VentilatorSettings(
            fio2=prop["fio2"],
            peep=prop["peep"],
            tidal_volume_ml=prop["tidal_volume_ml"],
            respiratory_rate=prop["respiratory_rate"],
            mode=prop["mode"],
        )

    hypox_cutoff = 88.0 if is_ards_or_copd else 92.0
    fixed_spo2 = [h["vitals"]["spo2"] for h in fixed_history]
    adapt_spo2 = [h["vitals"]["spo2"] for h in adaptive_history]
    fixed_dp = [h["vitals"]["driving_pressure"] for h in fixed_history]
    adapt_dp = [h["vitals"]["driving_pressure"] for h in adaptive_history]

    return {
        "fixed_history": fixed_history,
        "adaptive_history": adaptive_history,
        "fixed_summary": {
            "min_spo2": min(fixed_spo2),
            "mean_spo2": float(np.mean(fixed_spo2)),
            "hours_in_hypoxemia": sum(1 for s in fixed_spo2 if s < hypox_cutoff),
            "hours_in_high_driving_pressure": sum(1 for dp in fixed_dp if dp > 14.0),
            "mean_driving_pressure": float(np.mean(fixed_dp)),
        },
        "adaptive_summary": {
            "min_spo2": min(adapt_spo2),
            "mean_spo2": float(np.mean(adapt_spo2)),
            "hours_in_hypoxemia": sum(1 for s in adapt_spo2 if s < hypox_cutoff),
            "hours_in_high_driving_pressure": sum(1 for dp in adapt_dp if dp > 14.0),
            "mean_driving_pressure": float(np.mean(adapt_dp)),
        },
    }


class TestSimulationReproducibility(unittest.TestCase):
    """Test suite verifying deterministic 24h closed-loop simulation reproducibility."""

    def test_comparative_24h_simulation_reproducibility_and_burden_reduction(self):
        """Verify comparative 24h benchmark is deterministic and lowers clinical injury burden."""
        random.seed(42)
        np.random.seed(42)
        run_one = RespiratorySimulator().run_comparative_simulation(
            scenario="acute_lung_injury",
            total_steps=24,
        )

        random.seed(42)
        np.random.seed(42)
        run_two = RespiratorySimulator().run_comparative_simulation(
            scenario="acute_lung_injury",
            total_steps=24,
        )

        # Bit-for-bit identical serialized output across seeded runs
        json_one = json.dumps(run_one, default=lambda o: asdict(o), sort_keys=True)
        json_two = json.dumps(run_two, default=lambda o: asdict(o), sort_keys=True)
        self.assertEqual(json_one, json_two)

        # AI Adaptive controller adheres strictly to safety checks at every hour
        self.assertEqual(len(run_one["adaptive_history"]), 24)
        for record in run_one["adaptive_history"]:
            rec = record["recommendation"]
            self.assertTrue(rec.all_safety_passed)
            self.assertTrue(rec.safety_checks["plateau_limit_respected"])
            self.assertTrue(rec.safety_checks["vt_per_kg_safe"])
            self.assertLessEqual(record["vitals"]["plateau_pressure"], 30.0)

        # Adaptive strategy reduces hypoxemic and high-driving-pressure burden vs Fixed
        s_fix = run_one["summary"]["fixed_strategy"]
        s_ada = run_one["summary"]["adaptive_strategy"]
        self.assertLessEqual(s_ada["hours_in_hypoxemia"], s_fix["hours_in_hypoxemia"])
        self.assertLess(s_ada["hours_in_high_driving_pressure"], s_fix["hours_in_high_driving_pressure"])
        self.assertLess(s_ada["max_driving_pressure"], s_fix["max_driving_pressure"])
        self.assertGreaterEqual(s_ada["min_spo2"], s_fix["min_spo2"])

    def test_normal_ards_copd_24h_reproducibility_and_zero_safety_violations(self):
        """Verify 24h seeded closed-loop reproducibility and safety across Normal, ARDS, COPD."""
        profile_cases = {
            "normal": (
                PatientLungState(
                    compliance_ml_cmh2o=60.0,
                    airway_resistance=6.0,
                    shunt_fraction_base=0.08,
                    dead_space_ml=140.0,
                    hb_g_dl=13.0,
                    svo2=0.72,
                    vco2_ml_min=220.0,
                    hco3_meq_l=24.0,
                    pbw_kg=70.0,
                ),
                False,
                0.12,
            ),
            "ards": (
                PatientLungState(
                    compliance_ml_cmh2o=26.0,
                    airway_resistance=11.0,
                    shunt_fraction_base=0.30,
                    dead_space_ml=190.0,
                    hb_g_dl=11.5,
                    svo2=0.65,
                    vco2_ml_min=230.0,
                    hco3_meq_l=23.0,
                    pbw_kg=70.0,
                ),
                True,
                0.72,
            ),
            "copd": (
                PatientLungState(
                    compliance_ml_cmh2o=68.0,
                    airway_resistance=22.0,
                    shunt_fraction_base=0.18,
                    dead_space_ml=220.0,
                    hb_g_dl=13.5,
                    svo2=0.66,
                    vco2_ml_min=235.0,
                    hco3_meq_l=30.0,
                    pbw_kg=70.0,
                ),
                True,
                0.55,
            ),
        }

        for profile_name, (lung_state, is_ards_copd, risk) in profile_cases.items():
            with self.subTest(profile=profile_name):
                first = _run_profile_24h_closed_loop(
                    patient_template=lung_state,
                    is_ards_or_copd=is_ards_copd,
                    predicted_risk=risk,
                    seed=2026,
                    total_steps=24,
                )
                second = _run_profile_24h_closed_loop(
                    patient_template=lung_state,
                    is_ards_or_copd=is_ards_copd,
                    predicted_risk=risk,
                    seed=2026,
                    total_steps=24,
                )

                self.assertEqual(
                    json.dumps(first, sort_keys=True),
                    json.dumps(second, sort_keys=True),
                )
                self.assertEqual(len(first["adaptive_history"]), 24)
                for hour_rec in first["adaptive_history"]:
                    self.assertTrue(hour_rec["recommendation"]["all_safety_passed"])
                    self.assertLessEqual(hour_rec["vitals"]["plateau_pressure"], 30.0)

    def test_ards_and_copd_adaptive_strategy_reduces_burden_over_fixed_settings(self):
        """Verify AI Adaptive control mitigates hypoxemia and high driving pressure vs Fixed."""
        severe_ards = PatientLungState(
            compliance_ml_cmh2o=24.0,
            airway_resistance=11.0,
            shunt_fraction_base=0.42,
            dead_space_ml=190.0,
            hb_g_dl=11.5,
            svo2=0.62,
            vco2_ml_min=230.0,
            hco3_meq_l=22.0,
            pbw_kg=70.0,
        )
        ards_res = _run_profile_24h_closed_loop(
            patient_template=severe_ards,
            is_ards_or_copd=True,
            predicted_risk=0.78,
            seed=99,
            total_steps=24,
        )
        self.assertLess(
            ards_res["adaptive_summary"]["hours_in_high_driving_pressure"],
            ards_res["fixed_summary"]["hours_in_high_driving_pressure"],
        )
        self.assertLess(
            ards_res["adaptive_summary"]["hours_in_hypoxemia"],
            ards_res["fixed_summary"]["hours_in_hypoxemia"],
        )
        self.assertGreater(
            ards_res["adaptive_summary"]["mean_spo2"],
            ards_res["fixed_summary"]["mean_spo2"],
        )
        self.assertGreaterEqual(
            ards_res["adaptive_summary"]["min_spo2"],
            ards_res["fixed_summary"]["min_spo2"],
        )
        self.assertLessEqual(ards_res["adaptive_history"][-1]["vitals"]["driving_pressure"], 14.0)

        copd_flare = PatientLungState(
            compliance_ml_cmh2o=68.0,
            airway_resistance=22.0,
            shunt_fraction_base=0.42,
            dead_space_ml=220.0,
            hb_g_dl=13.5,
            svo2=0.62,
            vco2_ml_min=260.0,
            hco3_meq_l=30.0,
            pbw_kg=70.0,
        )
        copd_res = _run_profile_24h_closed_loop(
            patient_template=copd_flare,
            is_ards_or_copd=True,
            predicted_risk=0.68,
            seed=99,
            total_steps=24,
        )
        self.assertLess(
            copd_res["adaptive_summary"]["hours_in_hypoxemia"],
            copd_res["fixed_summary"]["hours_in_hypoxemia"],
        )
        self.assertGreater(
            copd_res["adaptive_summary"]["mean_spo2"],
            copd_res["fixed_summary"]["mean_spo2"],
        )
        self.assertGreater(
            copd_res["adaptive_history"][-1]["vitals"]["spo2"],
            copd_res["fixed_history"][-1]["vitals"]["spo2"],
        )
        for hour_rec in copd_res["adaptive_history"]:
            self.assertLessEqual(hour_rec["vitals"]["driving_pressure"], 14.0)
            self.assertLessEqual(hour_rec["vitals"]["plateau_pressure"], 30.0)


if __name__ == "__main__":
    unittest.main()
