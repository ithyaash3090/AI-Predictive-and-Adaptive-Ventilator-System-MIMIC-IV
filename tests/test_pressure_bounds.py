"""
Unit tests for plateau pressure (Pplat <= 30 cmH2O) and driving pressure
(DeltaP <= 14 cmH2O) safety ceiling enforcement in BoundedAdaptiveVentilatorController.
Verifies normal, borderline, and barotrauma-risk scenarios, protective Vt reduction,
PEEP ceiling capping, and safety_checks flags.

Assigned for Week 8 Task 8.7 (Issue #205) - Assigned to @mithunkarthik07.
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


class TestPressureBounds(unittest.TestCase):
    """Test suite verifying Pplat <= 30 cmH2O and DeltaP <= 14 cmH2O ceilings."""

    def setUp(self):
        self.controller = BoundedAdaptiveVentilatorController(SafetyConstraints())
        self.pbw_kg = 70.0  # Protective Vt range: [280.0, 560.0] mL

    def test_normal_pressures_pass_all_safety_ceilings(self):
        """Verify normal Pplat (20 cmH2O) and DeltaP (11 cmH2O) keep settings stable and pass checks."""
        current = VentilatorSettings(fio2=0.35, peep=8.0, tidal_volume_ml=420.0, respiratory_rate=16)
        vitals = {
            "spo2": 95.0,
            "respiratory_rate": 16.0,
            "plateau_pressure": 20.0,
            "driving_pressure": 11.0,
            "ph": 7.40,
        }

        rec = self.controller.evaluate_and_recommend(
            current_settings=current,
            patient_vitals=vitals,
            pbw_kg=self.pbw_kg,
            predicted_risk=0.12,
        )

        self.assertTrue(rec.safety_checks["plateau_limit_respected"])
        self.assertTrue(rec.safety_checks["peep_within_bounds"])
        self.assertTrue(rec.all_safety_passed)
        self.assertEqual(rec.setting_deltas["delta_tidal_volume_ml"], 0.0)

    def test_borderline_ceiling_pressures_compliant(self):
        """Verify exact borderline Pplat == 30.0 cmH2O and DeltaP == 14.0 cmH2O remain compliant."""
        current = VentilatorSettings(fio2=0.45, peep=16.0, tidal_volume_ml=420.0, respiratory_rate=18)
        vitals = {
            "spo2": 93.0,
            "respiratory_rate": 18.0,
            "plateau_pressure": 30.0,
            "driving_pressure": 14.0,
            "ph": 7.38,
        }

        rec = self.controller.evaluate_and_recommend(
            current_settings=current,
            patient_vitals=vitals,
            pbw_kg=self.pbw_kg,
            predicted_risk=0.20,
        )

        self.assertTrue(rec.safety_checks["plateau_limit_respected"])
        self.assertTrue(rec.all_safety_passed)
        self.assertEqual(rec.setting_deltas["delta_tidal_volume_ml"], 0.0)

    def test_excessive_driving_pressure_triggers_vt_reduction_with_acidosis_rr_compensation(self):
        """Verify DeltaP > 14.0 triggers bounded Vt reduction and RR compensation when acidotic."""
        current = VentilatorSettings(fio2=0.50, peep=10.0, tidal_volume_ml=460.0, respiratory_rate=20)
        vitals = {
            "spo2": 92.0,
            "respiratory_rate": 20.0,
            "plateau_pressure": 28.0,   # <= 30 cmH2O
            "driving_pressure": 18.0,   # > 14 cmH2O -> vt_reduction = (18-14)*10 = 40 mL
            "ph": 7.30,                 # < 7.35 -> +2 RR compensation
        }

        rec = self.controller.evaluate_and_recommend(
            current_settings=current,
            patient_vitals=vitals,
            pbw_kg=self.pbw_kg,
            predicted_risk=0.55,
            is_ards_or_copd=True,
        )

        self.assertTrue(rec.safety_checks["plateau_limit_respected"])
        self.assertLess(rec.setting_deltas["delta_tidal_volume_ml"], 0.0)
        self.assertAlmostEqual(rec.proposed_settings["tidal_volume_ml"], 420.0, places=1)
        self.assertEqual(rec.proposed_settings["respiratory_rate"], 22)
        self.assertTrue(rec.requires_clinician_approval)
        self.assertTrue(any("driving pressure" in r.lower() for r in rec.clinical_rationale))

    def test_barotrauma_risk_pplat_above_30_flags_safety_check_and_reduces_vt(self):
        """Verify Pplat > 30 and DeltaP > 14 fails plateau_limit_respected and triggers max Vt step down."""
        current = VentilatorSettings(fio2=0.70, peep=14.0, tidal_volume_ml=480.0, respiratory_rate=22)
        vitals = {
            "spo2": 87.0,
            "respiratory_rate": 24.0,
            "plateau_pressure": 35.0,   # > 30.0 cmH2O barotrauma ceiling
            "driving_pressure": 21.0,   # > 14.0 cmH2O -> bounded 50 mL Vt reduction
            "ph": 7.36,
        }

        rec = self.controller.evaluate_and_recommend(
            current_settings=current,
            patient_vitals=vitals,
            pbw_kg=self.pbw_kg,
            predicted_risk=0.80,
            is_ards_or_copd=True,
        )

        self.assertFalse(rec.safety_checks["plateau_limit_respected"])
        self.assertFalse(rec.all_safety_passed)
        self.assertTrue(rec.requires_clinician_approval)
        # Step down limited by max_vt_step_ml = 50.0 -> 430.0 mL
        self.assertAlmostEqual(rec.setting_deltas["delta_tidal_volume_ml"], -50.0, places=1)
        self.assertAlmostEqual(rec.proposed_settings["tidal_volume_ml"], 430.0, places=1)

    def test_peep_upper_ceiling_capped_at_20_cmh2o(self):
        """Verify hypoxemic PEEP escalation never exceeds max_peep (20.0 cmH2O)."""
        current = VentilatorSettings(fio2=0.75, peep=19.0, tidal_volume_ml=420.0, respiratory_rate=20)
        vitals = {
            "spo2": 84.0,
            "respiratory_rate": 24.0,
            "plateau_pressure": 29.0,
            "driving_pressure": 10.0,
            "ph": 7.38,
        }

        rec = self.controller.evaluate_and_recommend(
            current_settings=current,
            patient_vitals=vitals,
            pbw_kg=self.pbw_kg,
            predicted_risk=0.82,
            is_ards_or_copd=True,
        )

        self.assertLessEqual(rec.proposed_settings["peep"], 20.0)
        self.assertAlmostEqual(rec.proposed_settings["peep"], 20.0, places=1)
        self.assertTrue(rec.safety_checks["peep_within_bounds"])
        self.assertTrue(rec.safety_checks["max_step_peep_passed"])
        self.assertTrue(rec.safety_checks["plateau_limit_respected"])

    def test_derived_driving_pressure_fallback_triggers_barotrauma_protection(self):
        """Verify omitted driving_pressure falls back to (Pplat - PEEP) and enforces limits."""
        current = VentilatorSettings(fio2=0.60, peep=12.0, tidal_volume_ml=450.0, respiratory_rate=20)
        # driving_pressure intentionally omitted -> derived 32.0 - 12.0 = 20.0 cmH2O (>14)
        vitals = {
            "spo2": 91.0,
            "plateau_pressure": 32.0,
            "ph": 7.40,
        }

        rec = self.controller.evaluate_and_recommend(
            current_settings=current,
            patient_vitals=vitals,
            pbw_kg=self.pbw_kg,
            predicted_risk=0.60,
        )

        self.assertFalse(rec.safety_checks["plateau_limit_respected"])
        self.assertFalse(rec.all_safety_passed)
        self.assertLess(rec.setting_deltas["delta_tidal_volume_ml"], 0.0)


if __name__ == "__main__":
    unittest.main()
