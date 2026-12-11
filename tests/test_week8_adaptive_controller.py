"""
Unit tests for Week 8 Bounded Adaptive Ventilation Controller, Rate-of-Change
Limiter, and Tiered Clinician Supervision States (Tasks 8.4, 8.8, and 8.12 in
src/adaptive/controller.py).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.controller import (
    AdjustmentRecommendation,
    BoundedAdaptiveVentilatorController,
    SafetyConstraints,
    SupervisionMode,
    VentilatorSettings,
    apply_rate_of_change_limits,
    normalize_supervision_mode,
)


class TestWeek8AdaptiveController(unittest.TestCase):
    """Verify bounded controller architecture, rate limiters, and supervision tiers."""

    def setUp(self):
        self.controller = BoundedAdaptiveVentilatorController()
        self.base_settings = VentilatorSettings(
            fio2=0.40,
            peep=6.0,
            tidal_volume_ml=420.0,
            respiratory_rate=16,
        )

    def test_bounded_architecture_and_pbw_validation(self):
        with self.assertRaises(ValueError):
            self.controller.evaluate_and_recommend(
                self.base_settings,
                {"spo2": 94.0},
                pbw_kg=0.0,
                predicted_risk=0.2,
            )

        # Oversized Vt (> 8.0 mL/kg PBW for 60 kg -> max 480 mL) gets capped safely
        oversized = VentilatorSettings(fio2=0.40, peep=6.0, tidal_volume_ml=520.0, respiratory_rate=16)
        rec = self.controller.evaluate_and_recommend(
            oversized,
            {"spo2": 95.0, "plateau_pressure": 22.0, "driving_pressure": 12.0},
            pbw_kg=60.0,
            predicted_risk=0.15,
        )
        self.assertIsInstance(rec, AdjustmentRecommendation)
        self.assertLessEqual(rec.proposed_settings["vt_per_kg_pbw"], 8.0)
        self.assertTrue(rec.safety_checks["peep_within_bounds"])
        self.assertTrue(rec.all_safety_passed)
        self.assertIn("proposed_settings", rec.to_dict())

    def test_rate_of_change_limiter_clamps_upward_and_downward_jumps(self):
        constraints = SafetyConstraints()
        fio2_up, peep_up, vt_up, rr_up, notes_up = apply_rate_of_change_limits(
            current_settings=self.base_settings,
            proposed_fio2=0.90,
            proposed_peep=16.0,
            proposed_vt=560.0,
            proposed_rr=26,
            constraints=constraints,
        )
        self.assertAlmostEqual(fio2_up, 0.50, places=6)
        self.assertAlmostEqual(peep_up, 8.0, places=6)
        self.assertAlmostEqual(vt_up, 470.0, places=6)
        self.assertEqual(rr_up, 19)
        self.assertEqual(len(notes_up), 3)

        fio2_dn, peep_dn, vt_dn, rr_dn, notes_dn = apply_rate_of_change_limits(
            current_settings=VentilatorSettings(fio2=0.80, peep=14.0, tidal_volume_ml=480.0, respiratory_rate=22),
            proposed_fio2=0.30,
            proposed_peep=5.0,
            proposed_vt=320.0,
            proposed_rr=12,
            constraints=constraints,
        )
        self.assertAlmostEqual(fio2_dn, 0.70, places=6)
        self.assertAlmostEqual(peep_dn, 12.0, places=6)
        self.assertAlmostEqual(vt_dn, 430.0, places=6)
        self.assertEqual(rr_dn, 19)
        self.assertEqual(len(notes_dn), 3)

    def test_controller_enforces_step_limits_under_acute_hypoxemia_and_high_dp(self):
        rec = self.controller.evaluate_and_recommend(
            current_settings=self.base_settings,
            patient_vitals={"spo2": 82.0, "plateau_pressure": 29.0, "driving_pressure": 21.0, "ph": 7.30},
            pbw_kg=70.0,
            predicted_risk=0.88,
        )
        self.assertLessEqual(abs(rec.setting_deltas["delta_fio2"]), 0.10 + 1e-6)
        self.assertLessEqual(abs(rec.setting_deltas["delta_peep"]), 2.0 + 1e-6)
        self.assertLessEqual(abs(rec.setting_deltas["delta_tidal_volume_ml"]), 50.0 + 1e-6)
        self.assertTrue(rec.safety_checks["max_step_fio2_passed"])
        self.assertTrue(rec.safety_checks["max_step_peep_passed"])
        self.assertEqual(rec.urgency_level, "CRITICAL")

    def test_tiered_supervision_modes_autonomous_supervised_manual(self):
        self.assertEqual(normalize_supervision_mode("autonomous"), SupervisionMode.AUTONOMOUS)
        with self.assertRaises(ValueError):
            normalize_supervision_mode("invalid_mode")

        hypoxemic_vitals = {"spo2": 88.0, "plateau_pressure": 22.0, "driving_pressure": 12.0}

        # MANUAL freezes all settings at current_settings with zero deltas
        rec_manual = self.controller.evaluate_and_recommend(
            self.base_settings,
            hypoxemic_vitals,
            pbw_kg=70.0,
            predicted_risk=0.75,
            supervision_mode=SupervisionMode.MANUAL,
        )
        self.assertEqual(rec_manual.supervision_mode, "MANUAL")
        self.assertEqual(rec_manual.setting_deltas["delta_fio2"], 0.0)
        self.assertEqual(rec_manual.setting_deltas["delta_peep"], 0.0)
        self.assertEqual(rec_manual.setting_deltas["delta_tidal_volume_ml"], 0.0)
        self.assertTrue(rec_manual.requires_clinician_approval)
        self.assertTrue(any("MANUAL override active" in r for r in rec_manual.clinical_rationale))

        # SUPERVISED proposes bounded adjustment and requires clinician approval
        rec_sup = self.controller.evaluate_and_recommend(
            self.base_settings,
            hypoxemic_vitals,
            pbw_kg=70.0,
            predicted_risk=0.35,
            supervision_mode=SupervisionMode.SUPERVISED,
        )
        self.assertEqual(rec_sup.supervision_mode, "SUPERVISED")
        self.assertGreater(rec_sup.setting_deltas["delta_fio2"], 0.0)
        self.assertTrue(rec_sup.requires_clinician_approval)

        # AUTONOMOUS permits low/moderate bounded auto-titration without sign-off,
        # but escalates HIGH/CRITICAL risk for clinician confirmation
        rec_auto_mod = self.controller.evaluate_and_recommend(
            self.base_settings,
            hypoxemic_vitals,
            pbw_kg=70.0,
            predicted_risk=0.35,
            supervision_mode=SupervisionMode.AUTONOMOUS,
        )
        self.assertEqual(rec_auto_mod.supervision_mode, "AUTONOMOUS")
        self.assertFalse(rec_auto_mod.requires_clinician_approval)

        rec_auto_crit = self.controller.evaluate_and_recommend(
            self.base_settings,
            hypoxemic_vitals,
            pbw_kg=70.0,
            predicted_risk=0.85,
            supervision_mode=SupervisionMode.AUTONOMOUS,
        )
        self.assertTrue(rec_auto_crit.requires_clinician_approval)


if __name__ == "__main__":
    unittest.main()
