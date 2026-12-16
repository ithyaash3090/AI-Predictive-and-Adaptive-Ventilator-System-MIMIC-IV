"""
Unit tests for emergency Manual override fallback state and supervision mode
transitions in src/adaptive/controller.py (Week 8 Task 8.11 / Issue #209).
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
    SupervisionMode,
    VentilatorSettings,
    normalize_supervision_mode,
)


class TestEmergencyManualOverride(unittest.TestCase):
    """Verify Manual override freeze fallback and safe supervision transitions."""

    def setUp(self):
        self.controller = BoundedAdaptiveVentilatorController()
        self.acute_vitals = {
            "spo2": 82.0,
            "plateau_pressure": 28.0,
            "driving_pressure": 19.0,
            "ph": 7.28,
            "paco2": 52.0,
        }
        self.custom_settings = VentilatorSettings(
            fio2=0.55,
            peep=11.0,
            tidal_volume_ml=435.0,
            respiratory_rate=19,
            mode="PCV",
        )

    def test_manual_override_suspends_adjustments_and_preserves_settings_verbatim(self):
        rec = self.controller.evaluate_and_recommend(
            current_settings=self.custom_settings,
            patient_vitals=self.acute_vitals,
            pbw_kg=70.0,
            predicted_risk=0.92,
            is_ards_or_copd=True,
            supervision_mode=SupervisionMode.MANUAL,
        )

        self.assertEqual(rec.supervision_mode, "MANUAL")
        self.assertEqual(rec.setting_deltas["delta_fio2"], 0.0)
        self.assertEqual(rec.setting_deltas["delta_peep"], 0.0)
        self.assertEqual(rec.setting_deltas["delta_tidal_volume_ml"], 0.0)
        self.assertEqual(rec.setting_deltas["delta_respiratory_rate"], 0)

        self.assertAlmostEqual(rec.proposed_settings["fio2"], self.custom_settings.fio2, places=2)
        self.assertAlmostEqual(rec.proposed_settings["peep"], self.custom_settings.peep, places=1)
        self.assertAlmostEqual(
            rec.proposed_settings["tidal_volume_ml"],
            self.custom_settings.tidal_volume_ml,
            places=1,
        )
        self.assertEqual(
            rec.proposed_settings["respiratory_rate"],
            self.custom_settings.respiratory_rate,
        )
        self.assertEqual(rec.proposed_settings["mode"], self.custom_settings.mode)
        self.assertTrue(rec.requires_clinician_approval)
        self.assertTrue(any("MANUAL override active" in r for r in rec.clinical_rationale))

    def test_safe_transitions_between_autonomous_supervised_and_manual(self):
        # 1. Start in SUPERVISED (default)
        self.assertEqual(self.controller.supervision_mode, SupervisionMode.SUPERVISED)
        rec_sup = self.controller.evaluate_and_recommend(
            self.custom_settings,
            self.acute_vitals,
            pbw_kg=70.0,
            predicted_risk=0.35,
        )
        self.assertEqual(rec_sup.supervision_mode, "SUPERVISED")
        self.assertTrue(rec_sup.requires_clinician_approval)

        # 2. Transition to AUTONOMOUS
        mode_auto = self.controller.set_supervision_mode("autonomous")
        self.assertEqual(mode_auto, SupervisionMode.AUTONOMOUS)
        rec_auto = self.controller.evaluate_and_recommend(
            self.custom_settings,
            self.acute_vitals,
            pbw_kg=70.0,
            predicted_risk=0.35,
        )
        self.assertEqual(rec_auto.supervision_mode, "AUTONOMOUS")
        self.assertFalse(rec_auto.requires_clinician_approval)
        self.assertNotEqual(rec_auto.setting_deltas["delta_fio2"], 0.0)

        # 3. Emergency transition to MANUAL immediately suspends automated deltas
        mode_man = self.controller.set_supervision_mode(SupervisionMode.MANUAL)
        self.assertEqual(mode_man, SupervisionMode.MANUAL)
        rec_man = self.controller.evaluate_and_recommend(
            self.custom_settings,
            self.acute_vitals,
            pbw_kg=70.0,
            predicted_risk=0.35,
        )
        self.assertEqual(rec_man.supervision_mode, "MANUAL")
        self.assertEqual(rec_man.setting_deltas["delta_fio2"], 0.0)
        self.assertEqual(rec_man.setting_deltas["delta_peep"], 0.0)
        self.assertEqual(rec_man.setting_deltas["delta_tidal_volume_ml"], 0.0)
        self.assertTrue(rec_man.requires_clinician_approval)

        # 4. Recover back to SUPERVISED
        mode_back = self.controller.set_supervision_mode("SUPERVISED")
        self.assertEqual(mode_back, SupervisionMode.SUPERVISED)
        rec_back = self.controller.evaluate_and_recommend(
            self.custom_settings,
            self.acute_vitals,
            pbw_kg=70.0,
            predicted_risk=0.35,
        )
        self.assertEqual(rec_back.supervision_mode, "SUPERVISED")
        self.assertNotEqual(rec_back.setting_deltas["delta_fio2"], 0.0)

    def test_invalid_supervision_mode_rejected(self):
        with self.assertRaises(ValueError):
            normalize_supervision_mode("emergency_unknown")
        with self.assertRaises(ValueError):
            self.controller.set_supervision_mode("bypass")


if __name__ == "__main__":
    unittest.main()
