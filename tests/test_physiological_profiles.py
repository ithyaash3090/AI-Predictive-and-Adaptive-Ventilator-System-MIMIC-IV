"""
Unit tests for patient physiological lung profile presets and validation
in src/adaptive/profiles.py.

Assigned for Week 9 Task 9.3 (Issue #223) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.controller import VentilatorSettings
from src.adaptive.profiles import (
    PatientPhysiologicalProfile,
    get_physiological_profile,
    list_physiological_profiles,
)
from src.adaptive.simulator import PatientLungState, RespiratorySimulator


class TestPhysiologicalProfiles(unittest.TestCase):
    """Test suite verifying physiological profile presets and boundary validation."""

    def test_list_and_retrieve_all_required_presets(self):
        """Verify all four required presets exist and support flexible lookup names."""
        keys = list_physiological_profiles()
        self.assertEqual(keys, ["normal", "ards", "copd", "severe_hypoxemia"])

        profiles = list_physiological_profiles(as_profiles=True)
        self.assertEqual(len(profiles), 4)
        self.assertTrue(all(isinstance(p, PatientPhysiologicalProfile) for p in profiles))

        aliases = [
            ("Normal", "Normal"),
            ("ards", "ARDS"),
            ("  COPD ", "COPD"),
            ("Severe Hypoxemia", "Severe Hypoxemia"),
            ("severe-hypoxemia", "Severe Hypoxemia"),
        ]
        for query, expected_name in aliases:
            with self.subTest(query=query):
                profile = get_physiological_profile(query)
                self.assertEqual(profile.name, expected_name)
                self.assertGreater(profile.compliance, 0.0)
                self.assertGreater(profile.resistance, 0.0)
                self.assertGreater(profile.shunt_fraction, 0.0)
                self.assertGreater(profile.baseline_paco2, 0.0)
                self.assertGreater(profile.pbw_kg, 0.0)

    def test_clinical_physiology_differentiation_across_presets(self):
        """Verify pathophysiological parameters follow expected ICU disease distinctions."""
        normal = get_physiological_profile("normal")
        ards = get_physiological_profile("ards")
        copd = get_physiological_profile("copd")
        severe = get_physiological_profile("severe_hypoxemia")

        # Stiff lungs in ARDS and Severe Hypoxemia; elevated compliance in emphysematous COPD
        self.assertLess(ards.compliance_ml_cmh2o, normal.compliance_ml_cmh2o)
        self.assertLess(severe.compliance_ml_cmh2o, ards.compliance_ml_cmh2o)
        self.assertGreater(copd.compliance_ml_cmh2o, normal.compliance_ml_cmh2o)

        # High airway resistance and chronic CO2 retention in COPD
        self.assertGreater(copd.airway_resistance, normal.airway_resistance)
        self.assertGreater(copd.airway_resistance, ards.airway_resistance)
        self.assertGreater(copd.baseline_paco2_mmhg, normal.baseline_paco2_mmhg)

        # Escalating intrapulmonary shunt from Normal -> ARDS -> Severe Hypoxemia
        self.assertGreater(ards.shunt_fraction_base, normal.shunt_fraction_base)
        self.assertGreater(severe.shunt_fraction_base, ards.shunt_fraction_base)

        self.assertFalse(normal.is_ards_or_copd)
        self.assertTrue(ards.is_ards_or_copd)
        self.assertTrue(copd.is_ards_or_copd)
        self.assertTrue(severe.is_ards_or_copd)

    def test_get_profile_returns_isolated_copies_and_supports_pbw_override(self):
        """Verify returned profiles are isolated copies and support validated PBW overrides."""
        ards_copy = get_physiological_profile("ards", pbw_kg=58.0)
        self.assertAlmostEqual(ards_copy.pbw_kg, 58.0, places=2)
        ards_copy.compliance_ml_cmh2o = 35.0

        fresh_ards = get_physiological_profile("ards")
        self.assertAlmostEqual(fresh_ards.compliance_ml_cmh2o, 26.0, places=2)
        self.assertAlmostEqual(fresh_ards.pbw_kg, 70.0, places=2)

    def test_helper_input_validation_rejects_invalid_queries_and_flags(self):
        """Verify helper functions reject empty, non-string, or unknown preset inputs."""
        for bad_name in ["", "   ", "pneumothorax", None, 42]:
            with self.subTest(bad_name=bad_name):
                with self.assertRaises(ValueError):
                    get_physiological_profile(bad_name)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            get_physiological_profile("normal", pbw_kg=10.0)

        with self.assertRaises(ValueError):
            list_physiological_profiles(as_profiles="true")  # type: ignore[arg-type]

    def test_boundary_validation_accepts_limits_and_rejects_out_of_range_fields(self):
        """Verify exact inclusive physiological boundaries succeed and out-of-range inputs fail."""
        lower_edge = PatientPhysiologicalProfile(
            name="LowerEdge",
            compliance_ml_cmh2o=10.0,
            airway_resistance=1.0,
            shunt_fraction_base=0.02,
            baseline_paco2_mmhg=15.0,
            pbw_kg=25.0,
        )
        self.assertEqual(lower_edge.to_dict()["compliance_ml_cmh2o"], 10.0)

        upper_edge = PatientPhysiologicalProfile(
            name="UpperEdge",
            compliance_ml_cmh2o=120.0,
            airway_resistance=50.0,
            shunt_fraction_base=0.65,
            baseline_paco2_mmhg=120.0,
            pbw_kg=200.0,
        )
        self.assertEqual(upper_edge.to_dict()["pbw_kg"], 200.0)

        invalid_kwargs_cases = [
            {"name": "   "},
            {"is_ards_or_copd": "yes"},
            {"compliance_ml_cmh2o": 9.9},
            {"compliance_ml_cmh2o": 120.1},
            {"compliance_ml_cmh2o": float("nan")},
            {"airway_resistance": 0.5},
            {"airway_resistance": 50.5},
            {"shunt_fraction_base": -0.05},
            {"shunt_fraction_base": 0.0},
            {"shunt_fraction_base": 0.70},
            {"baseline_paco2_mmhg": 10.0},
            {"baseline_paco2_mmhg": 125.0},
            {"pbw_kg": 0.0},
            {"pbw_kg": 250.0},
            {"pbw_kg": True},
            {"svo2": float("inf")},
        ]
        base_kwargs = {
            "name": "Custom",
            "compliance_ml_cmh2o": 45.0,
            "airway_resistance": 8.0,
            "shunt_fraction_base": 0.15,
            "baseline_paco2_mmhg": 42.0,
            "pbw_kg": 70.0,
        }
        for bad_override in invalid_kwargs_cases:
            with self.subTest(bad_override=bad_override):
                params = {**base_kwargs, **bad_override}
                with self.assertRaises(ValueError):
                    PatientPhysiologicalProfile(**params)

    def test_profiles_convert_to_lung_state_and_run_simulator_cleanly(self):
        """Verify every preset converts into PatientLungState and executes simulator physics."""
        settings = VentilatorSettings(fio2=0.50, peep=8.0, tidal_volume_ml=420.0, respiratory_rate=16)
        sim = RespiratorySimulator()

        for key in list_physiological_profiles():
            with self.subTest(profile=key):
                profile = get_physiological_profile(key)
                lung_state = profile.to_lung_state()
                self.assertIsInstance(lung_state, PatientLungState)

                telemetry = sim.calculate_mechanics_and_gas_exchange(settings, lung_state)
                self.assertTrue(math.isfinite(telemetry["plateau_pressure"]))
                self.assertTrue(math.isfinite(telemetry["driving_pressure"]))
                self.assertTrue(math.isfinite(telemetry["spo2"]))
                self.assertTrue(math.isfinite(telemetry["paco2"]))
                self.assertEqual(telemetry["vt_per_kg_pbw"], 6.0)


if __name__ == "__main__":
    unittest.main()
