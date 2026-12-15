"""
Unit tests for Predicted Body Weight (PBW) tidal volume bounds: 4.0 <= Vt <= 8.0 mL/kg.
Verifies BoundedAdaptiveVentilatorController across ARDS, COPD, and normal profiles,
extreme low/high PBW patient weights, and safety guardrail flags near boundary limits.

Assigned for Week 8 Task 8.3 (Issue #201) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.controller import (
    BoundedAdaptiveVentilatorController,
    SafetyConstraints,
    VentilatorSettings,
)


class TestTidalVolumeBounds(unittest.TestCase):
    """Test suite verifying PBW-normalized tidal volume bounds (4.0 - 8.0 mL/kg)."""

    def setUp(self):
        self.controller = BoundedAdaptiveVentilatorController(SafetyConstraints())

    def test_ards_profile_reduces_vt_within_protective_bounds(self):
        """Verify ARDS profile with high driving pressure steps Vt down without violating 4.0 mL/kg floor."""
        pbw_kg = 65.0  # Bounds: [260.0, 520.0] mL
        # Start near lower boundary (4.2 mL/kg = 273 mL) with high driving pressure (19 cmH2O)
        current = VentilatorSettings(fio2=0.65, peep=12.0, tidal_volume_ml=273.0, respiratory_rate=22)
        vitals = {
            "spo2": 89.0,
            "respiratory_rate": 24.0,
            "plateau_pressure": 29.0,
            "driving_pressure": 19.0,
            "ph": 7.30,
        }

        rec = self.controller.evaluate_and_recommend(
            current_settings=current,
            patient_vitals=vitals,
            pbw_kg=pbw_kg,
            predicted_risk=0.72,
            is_ards_or_copd=True,
        )

        prop_vt = rec.proposed_settings["tidal_volume_ml"]
        prop_vt_kg = rec.proposed_settings["vt_per_kg_pbw"]
        # Clamped cleanly at 4.0 * 65.0 = 260.0 mL
        self.assertGreaterEqual(prop_vt, 4.0 * pbw_kg)
        self.assertLessEqual(prop_vt, 8.0 * pbw_kg)
        self.assertAlmostEqual(prop_vt, 260.0, places=1)
        self.assertAlmostEqual(prop_vt_kg, 4.0, places=2)
        self.assertTrue(rec.safety_checks["vt_per_kg_safe"])
        self.assertTrue(rec.requires_clinician_approval)

    def test_copd_profile_caps_excessive_vt_at_upper_bound(self):
        """Verify COPD profile with excessive Vt is capped at 8.0 mL/kg PBW."""
        pbw_kg = 60.0  # Bounds: [240.0, 480.0] mL
        # Start at 510 mL (8.5 mL/kg, within 50 mL step of 480 mL)
        current = VentilatorSettings(fio2=0.40, peep=6.0, tidal_volume_ml=510.0, respiratory_rate=16)
        vitals = {
            "spo2": 90.0,
            "respiratory_rate": 18.0,
            "plateau_pressure": 19.0,
            "driving_pressure": 13.0,
            "ph": 7.38,
        }

        rec = self.controller.evaluate_and_recommend(
            current_settings=current,
            patient_vitals=vitals,
            pbw_kg=pbw_kg,
            predicted_risk=0.20,
            is_ards_or_copd=True,
        )

        self.assertAlmostEqual(rec.proposed_settings["tidal_volume_ml"], 480.0, places=1)
        self.assertAlmostEqual(rec.proposed_settings["vt_per_kg_pbw"], 8.0, places=2)
        self.assertTrue(rec.safety_checks["vt_per_kg_safe"])
        self.assertTrue(rec.requires_clinician_approval)

    def test_normal_profile_maintains_lung_protective_target(self):
        """Verify normal profile at 6.0 mL/kg PBW remains stable and passes all safety checks."""
        pbw_kg = 70.0  # Target 6.0 mL/kg = 420.0 mL
        current = VentilatorSettings(fio2=0.30, peep=5.0, tidal_volume_ml=420.0, respiratory_rate=16)
        vitals = {
            "spo2": 95.0,
            "respiratory_rate": 16.0,
            "plateau_pressure": 16.0,
            "driving_pressure": 11.0,
            "ph": 7.40,
        }

        rec = self.controller.evaluate_and_recommend(
            current_settings=current,
            patient_vitals=vitals,
            pbw_kg=pbw_kg,
            predicted_risk=0.10,
            is_ards_or_copd=False,
        )

        self.assertAlmostEqual(rec.proposed_settings["tidal_volume_ml"], 420.0, places=1)
        self.assertAlmostEqual(rec.proposed_settings["vt_per_kg_pbw"], 6.0, places=2)
        self.assertTrue(rec.safety_checks["vt_per_kg_safe"])
        self.assertTrue(rec.all_safety_passed)

    def test_extreme_low_and_high_pbw_clamping(self):
        """Verify PBW-normalized clamping across extreme low (35 kg) and high (110 kg) weights."""
        # Extreme low PBW = 35.0 kg -> valid range [140.0, 280.0] mL
        low_pbw = 35.0
        low_current = VentilatorSettings(fio2=0.50, peep=8.0, tidal_volume_ml=160.0, respiratory_rate=22)
        low_vitals = {"spo2": 91.0, "plateau_pressure": 25.0, "driving_pressure": 17.0, "ph": 7.36}
        low_rec = self.controller.evaluate_and_recommend(
            current_settings=low_current,
            patient_vitals=low_vitals,
            pbw_kg=low_pbw,
            predicted_risk=0.55,
            is_ards_or_copd=True,
        )
        self.assertGreaterEqual(low_rec.proposed_settings["tidal_volume_ml"], 4.0 * low_pbw)
        self.assertLessEqual(low_rec.proposed_settings["tidal_volume_ml"], 8.0 * low_pbw)
        self.assertTrue(low_rec.safety_checks["vt_per_kg_safe"])

        # Extreme high PBW = 110.0 kg -> valid range [440.0, 880.0] mL
        high_pbw = 110.0
        high_current = VentilatorSettings(fio2=0.40, peep=6.0, tidal_volume_ml=910.0, respiratory_rate=14)
        high_vitals = {"spo2": 95.0, "plateau_pressure": 20.0, "driving_pressure": 12.0, "ph": 7.40}
        high_rec = self.controller.evaluate_and_recommend(
            current_settings=high_current,
            patient_vitals=high_vitals,
            pbw_kg=high_pbw,
            predicted_risk=0.15,
            is_ards_or_copd=False,
        )
        self.assertAlmostEqual(high_rec.proposed_settings["tidal_volume_ml"], 880.0, places=1)
        self.assertAlmostEqual(high_rec.proposed_settings["vt_per_kg_pbw"], 8.0, places=2)
        self.assertTrue(high_rec.safety_checks["vt_per_kg_safe"])

    def test_safety_guardrail_flags_extreme_out_of_bound_vt(self):
        """Verify vt_per_kg_safe and all_safety_passed flag when step limit prevents full single-step clamp."""
        pbw_kg = 50.0  # Max Vt = 400.0 mL
        # Current Vt is 600 mL (12.0 mL/kg); max single-step reduction is 50 mL -> 550 mL (11.0 mL/kg)
        current = VentilatorSettings(fio2=0.40, peep=5.0, tidal_volume_ml=600.0, respiratory_rate=16)
        vitals = {"spo2": 95.0, "plateau_pressure": 22.0, "driving_pressure": 13.0, "ph": 7.40}

        rec = self.controller.evaluate_and_recommend(
            current_settings=current,
            patient_vitals=vitals,
            pbw_kg=pbw_kg,
            predicted_risk=0.20,
            is_ards_or_copd=False,
        )

        self.assertAlmostEqual(rec.proposed_settings["tidal_volume_ml"], 550.0, places=1)
        self.assertFalse(rec.safety_checks["vt_per_kg_safe"])
        self.assertFalse(rec.all_safety_passed)
        self.assertTrue(rec.requires_clinician_approval)


if __name__ == "__main__":
    unittest.main()
