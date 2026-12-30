"""
Bounded Adaptive Ventilation Controller.
Implements clinical safety constraints (ARDSNet / Lung-Protective Ventilation),
bounded setting adjustments, rate-of-change limiters, predictive risk-guided
adaptation, and tiered clinician supervision states (Autonomous, Supervised, Manual).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


class SupervisionMode(str, Enum):
    """Tiered clinician supervision states for closed-loop ventilator control."""
    AUTONOMOUS = "AUTONOMOUS"
    SUPERVISED = "SUPERVISED"
    MANUAL = "MANUAL"


def normalize_supervision_mode(mode: Union[SupervisionMode, str]) -> SupervisionMode:
    """Validate and normalize a supervision mode string or enum."""
    if isinstance(mode, SupervisionMode):
        return mode
    cleaned = str(mode).strip().upper()
    try:
        return SupervisionMode(cleaned)
    except ValueError as err:
        valid = [m.value for m in SupervisionMode]
        raise ValueError(f"Unsupported supervision mode '{mode}'. Must be one of {valid}.") from err


@dataclass
class VentilatorSettings:
    fio2: float             # Fraction of inspired oxygen (0.21 - 1.0)
    peep: float             # Positive end-expiratory pressure (cmH2O)
    tidal_volume_ml: float  # Tidal volume (mL)
    respiratory_rate: int   # Breaths per minute (bpm)
    mode: str = "VCV"       # Volume Control Ventilation or PCV

    def to_dict(self) -> Dict[str, Any]:
        """Serialize ventilator settings to dictionary."""
        return asdict(self)


@dataclass
class SafetyConstraints:
    min_fio2: float = 0.21
    max_fio2: float = 1.00
    min_peep: float = 5.0
    max_peep: float = 20.0
    min_vt_per_kg: float = 4.0   # mL/kg PBW
    max_vt_per_kg: float = 8.0   # mL/kg PBW
    target_vt_per_kg: float = 6.0  # mL/kg PBW (Standard Lung-Protective)
    max_plateau_pressure: float = 30.0  # cmH2O (Barotrauma threshold)
    max_driving_pressure: float = 14.0  # cmH2O (Lung injury threshold)
    max_fio2_step: float = 0.10         # Maximum step change per cycle
    max_peep_step: float = 2.0          # Maximum step change per cycle
    max_vt_step_ml: float = 50.0        # Maximum step change per cycle
    max_rr_step: int = 3                # Maximum step change per cycle
    target_spo2_min: float = 92.0       # % (Standard target)
    target_spo2_max: float = 96.0       # % (Standard target)
    target_spo2_ards_min: float = 88.0  # % (Permissive hypoxemia in ARDS)
    target_spo2_ards_max: float = 92.0  # %

    def to_dict(self) -> Dict[str, Any]:
        """Serialize safety constraints to dictionary."""
        return asdict(self)


@dataclass
class AdjustmentRecommendation:
    current_settings: Dict[str, Any]
    proposed_settings: Dict[str, Any]
    setting_deltas: Dict[str, float]
    predicted_risk: float
    urgency_level: str  # "LOW", "MODERATE", "HIGH", "CRITICAL"
    clinical_rationale: List[str]
    safety_checks: Dict[str, bool]
    all_safety_passed: bool
    requires_clinician_approval: bool
    supervision_mode: str = SupervisionMode.SUPERVISED.value
    ml_predicted_settings: Optional[Dict[str, Any]] = None
    phenotype_envelope: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize recommendation output to dictionary."""
        return asdict(self)


def apply_rate_of_change_limits(
    current_settings: VentilatorSettings,
    proposed_fio2: float,
    proposed_peep: float,
    proposed_vt: float,
    proposed_rr: int,
    constraints: SafetyConstraints,
) -> Tuple[float, float, float, int, List[str]]:
    """
    Enforce symmetrical single-cycle rate-of-change limits:
      |Delta PEEP| <= constraints.max_peep_step (default 2.0 cmH2O)
      |Delta FiO2| <= constraints.max_fio2_step (default 0.10)
      |Delta Vt|   <= constraints.max_vt_step_ml (default 50.0 mL)
      |Delta RR|   <= constraints.max_rr_step (default 3 bpm)
    """
    notes: List[str] = []

    clamped_fio2 = float(
        np.clip(
            proposed_fio2,
            current_settings.fio2 - constraints.max_fio2_step,
            current_settings.fio2 + constraints.max_fio2_step,
        )
    )
    if abs(proposed_fio2 - clamped_fio2) > 1e-6:
        notes.append(
            f"Rate limiter clamped FiO2 step to +/-{constraints.max_fio2_step:.2f} "
            f"({clamped_fio2:.2f})."
        )

    clamped_peep = float(
        np.clip(
            proposed_peep,
            current_settings.peep - constraints.max_peep_step,
            current_settings.peep + constraints.max_peep_step,
        )
    )
    if abs(proposed_peep - clamped_peep) > 1e-6:
        notes.append(
            f"Rate limiter clamped PEEP step to +/-{constraints.max_peep_step:.1f} cmH2O "
            f"({clamped_peep:.1f} cmH2O)."
        )

    clamped_vt = float(
        np.clip(
            proposed_vt,
            current_settings.tidal_volume_ml - constraints.max_vt_step_ml,
            current_settings.tidal_volume_ml + constraints.max_vt_step_ml,
        )
    )
    if abs(proposed_vt - clamped_vt) > 1e-6:
        notes.append(
            f"Rate limiter clamped Vt step to +/-{constraints.max_vt_step_ml:.0f} mL "
            f"({clamped_vt:.0f} mL)."
        )

    clamped_rr = int(
        np.clip(
            proposed_rr,
            current_settings.respiratory_rate - constraints.max_rr_step,
            current_settings.respiratory_rate + constraints.max_rr_step,
        )
    )
    return clamped_fio2, clamped_peep, clamped_vt, clamped_rr, notes


class BoundedAdaptiveVentilatorController:
    """
    Adaptive Ventilator Controller adhering to strict Lung-Protective guidelines.
    Combines machine learning risk predictions with clinical protocol bounds,
    rate-of-change limiters, and tiered clinician supervision states.
    """

    def __init__(
        self,
        constraints: Optional[SafetyConstraints] = None,
        default_supervision_mode: Union[SupervisionMode, str] = SupervisionMode.SUPERVISED,
    ):
        self.constraints = constraints or SafetyConstraints()
        self.supervision_mode = normalize_supervision_mode(default_supervision_mode)

    def set_supervision_mode(self, mode: Union[SupervisionMode, str]) -> SupervisionMode:
        """Update the active clinician supervision state."""
        self.supervision_mode = normalize_supervision_mode(mode)
        return self.supervision_mode

    def _compute_urgency(self, predicted_risk: float) -> str:
        if predicted_risk < 0.25:
            return "LOW"
        if predicted_risk < 0.50:
            return "MODERATE"
        if predicted_risk < 0.75:
            return "HIGH"
        return "CRITICAL"

    def _audit_safety_checks(
        self,
        current_settings: VentilatorSettings,
        prop_fio2: float,
        prop_peep: float,
        prop_vt: float,
        pbw_kg: float,
        plateau_p: float,
    ) -> Dict[str, bool]:
        c = self.constraints
        return {
            "fio2_within_bounds": (c.min_fio2 <= prop_fio2 <= c.max_fio2),
            "peep_within_bounds": (c.min_peep <= prop_peep <= c.max_peep),
            "vt_per_kg_safe": (c.min_vt_per_kg <= (prop_vt / pbw_kg) <= c.max_vt_per_kg),
            "max_step_fio2_passed": abs(prop_fio2 - current_settings.fio2) <= c.max_fio2_step + 1e-4,
            "max_step_peep_passed": abs(prop_peep - current_settings.peep) <= c.max_peep_step + 1e-4,
            "plateau_limit_respected": (plateau_p <= c.max_plateau_pressure),
        }

    def evaluate_and_recommend(
        self,
        current_settings: VentilatorSettings,
        patient_vitals: Dict[str, float],
        pbw_kg: float,
        predicted_risk: float,
        is_ards_or_copd: bool = False,
        supervision_mode: Optional[Union[SupervisionMode, str]] = None,
        ml_predicted_targets: Optional[Dict[str, float]] = None,
        phenotype_envelope: Optional[Dict[str, Any]] = None,
    ) -> AdjustmentRecommendation:
        """
        Determine personalized, bounded adjustments to ventilator settings
        based on current patient physiology, lung mechanics, AI predicted risk,
        and the active clinician supervision mode.
        """
        if pbw_kg <= 0:
            raise ValueError(f"pbw_kg must be positive, got {pbw_kg}")

        active_mode = (
            normalize_supervision_mode(supervision_mode)
            if supervision_mode is not None
            else self.supervision_mode
        )
        c = self.constraints
        rationale: List[str] = []

        current_spo2 = float(patient_vitals.get("spo2", 95.0))
        plateau_p = float(patient_vitals.get("plateau_pressure", 22.0))
        driving_p = float(patient_vitals.get("driving_pressure", plateau_p - current_settings.peep))
        ph = float(patient_vitals.get("ph", 7.40))
        urgency = self._compute_urgency(float(predicted_risk))

        # Manual override fallback suspends all automated changes immediately
        if active_mode == SupervisionMode.MANUAL:
            prop_fio2 = float(current_settings.fio2)
            prop_peep = float(current_settings.peep)
            prop_vt = float(current_settings.tidal_volume_ml)
            prop_rr = int(current_settings.respiratory_rate)
            rationale.append(
                "MANUAL override active: automated titration suspended; "
                "maintaining clinician-set ventilator parameters."
            )
            checks = self._audit_safety_checks(
                current_settings, prop_fio2, prop_peep, prop_vt, pbw_kg, plateau_p
            )
            return AdjustmentRecommendation(
                current_settings=asdict(current_settings),
                proposed_settings={
                    "fio2": round(prop_fio2, 2),
                    "peep": round(prop_peep, 1),
                    "tidal_volume_ml": round(prop_vt, 1),
                    "respiratory_rate": int(prop_rr),
                    "vt_per_kg_pbw": round(prop_vt / pbw_kg, 2),
                    "mode": current_settings.mode,
                },
                setting_deltas={
                    "delta_fio2": 0.0,
                    "delta_peep": 0.0,
                    "delta_tidal_volume_ml": 0.0,
                    "delta_respiratory_rate": 0,
                },
                predicted_risk=round(float(predicted_risk), 3),
                urgency_level=urgency,
                clinical_rationale=rationale,
                safety_checks=checks,
                all_safety_passed=all(checks.values()),
                requires_clinician_approval=True,
                supervision_mode=active_mode.value,
            )

        # 1. Determine disease-phenotype target SpO2 & respiratory envelope
        if phenotype_envelope:
            target_spo2_min = float(phenotype_envelope.get("spo2_min", c.target_spo2_ards_min if is_ards_or_copd else c.target_spo2_min))
            target_spo2_max = float(phenotype_envelope.get("spo2_max", c.target_spo2_ards_max if is_ards_or_copd else c.target_spo2_max))
            env_peep_min = max(c.min_peep, float(phenotype_envelope.get("peep_min", c.min_peep)))
            env_peep_max = min(c.max_peep, float(phenotype_envelope.get("peep_max", c.max_peep)))
            env_vt_min_kg = max(c.min_vt_per_kg, float(phenotype_envelope.get("vt_kg_min", c.min_vt_per_kg)))
            env_vt_max_kg = min(c.max_vt_per_kg, float(phenotype_envelope.get("vt_kg_max", c.max_vt_per_kg)))
            env_dp_limit = min(c.max_driving_pressure, float(phenotype_envelope.get("driving_pressure_limit", c.max_driving_pressure)))
            env_rr_max = min(30, max(20, int(phenotype_envelope.get("rr_max", 28))))
        else:
            target_spo2_min = c.target_spo2_ards_min if is_ards_or_copd else c.target_spo2_min
            target_spo2_max = c.target_spo2_ards_max if is_ards_or_copd else c.target_spo2_max
            env_peep_min = c.min_peep
            env_peep_max = c.max_peep
            env_vt_min_kg = c.min_vt_per_kg
            env_vt_max_kg = c.max_vt_per_kg
            env_dp_limit = c.max_driving_pressure
            env_rr_max = 28

        prop_fio2 = float(current_settings.fio2)
        prop_peep = float(current_settings.peep)
        prop_vt = float(current_settings.tidal_volume_ml)
        prop_rr = int(current_settings.respiratory_rate)

        # Blend personalized ML-predicted ventilator targets (if provided) before safety bounding
        if ml_predicted_targets:
            ml_fio2 = ml_predicted_targets.get("fio2")
            ml_peep = ml_predicted_targets.get("peep")
            ml_vt = ml_predicted_targets.get("tidal_volume_ml")
            ml_rr = ml_predicted_targets.get("respiratory_rate")
            if ml_fio2 is not None:
                prop_fio2 = 0.5 * prop_fio2 + 0.5 * float(ml_fio2)
            if ml_peep is not None:
                prop_peep = 0.5 * prop_peep + 0.5 * float(ml_peep)
            if ml_vt is not None:
                prop_vt = 0.5 * prop_vt + 0.5 * float(ml_vt)
            if ml_rr is not None:
                prop_rr = int(round(0.5 * prop_rr + 0.5 * float(ml_rr)))
            rationale.append(
                f"ML Titration Regressor initialized personalized targets "
                f"(FiO2 {prop_fio2:.2f}, PEEP {prop_peep:.1f}, Vt {prop_vt:.0f} mL, RR {prop_rr} bpm) "
                f"for {phenotype_envelope.get('phenotype', 'patient profile') if phenotype_envelope else 'patient state'}."
            )

        # --- A. OXYGENATION MANAGEMENT (FiO2 & PEEP Titration) ---
        if current_spo2 < target_spo2_min:
            deficit = target_spo2_min - current_spo2
            rationale.append(f"SpO2 ({current_spo2:.1f}%) is below target ({target_spo2_min:.0f}%).")

            fio2_step = min(c.max_fio2_step, max(0.05, 0.02 * deficit))
            prop_fio2 = min(c.max_fio2, prop_fio2 + fio2_step)
            rationale.append(f"Titrating FiO2 +{fio2_step:.2f} (Target: {prop_fio2:.2f}).")

            if (predicted_risk >= 0.40 or current_settings.fio2 >= 0.50) and prop_peep < env_peep_max:
                peep_step = min(c.max_peep_step, 2.0)
                prop_peep = min(env_peep_max, prop_peep + peep_step)
                rationale.append(
                    f"High risk / refractory hypoxemia: Titrating PEEP +{peep_step:.1f} cmH2O "
                    "to recruit atelectatic lung units."
                )

        elif current_spo2 > target_spo2_max and current_settings.fio2 > 0.30:
            rationale.append(
                f"SpO2 ({current_spo2:.1f}%) is above target range. "
                "Weaning oxygen support to prevent absorption atelectasis and hyperoxic injury."
            )
            fio2_step = min(c.max_fio2_step, 0.05)
            prop_fio2 = max(c.min_fio2, prop_fio2 - fio2_step)

            if prop_fio2 <= 0.40 and prop_peep > env_peep_min and predicted_risk < 0.30:
                peep_step = min(c.max_peep_step, 1.0)
                prop_peep = max(env_peep_min, prop_peep - peep_step)
                rationale.append(f"Patient stable: Weaning PEEP -{peep_step:.1f} cmH2O.")

        # --- B. LUNG-PROTECTIVE VENTILATION (Driving Pressure & Vt Titration) ---
        min_vt = env_vt_min_kg * pbw_kg
        max_vt = env_vt_max_kg * pbw_kg

        if driving_p > env_dp_limit:
            rationale.append(
                f"Excessive driving pressure ({driving_p:.1f} cmH2O > {env_dp_limit} cmH2O). "
                "High risk of volutrauma/strain."
            )
            vt_reduction = min(c.max_vt_step_ml, max(25.0, (driving_p - env_dp_limit) * 10.0))
            prop_vt = max(min_vt, prop_vt - vt_reduction)
            rationale.append(
                f"Reducing tidal volume to {prop_vt:.0f} mL ({prop_vt / pbw_kg:.1f} mL/kg PBW) "
                "to lower transpulmonary driving pressure."
            )

            if ph < 7.35 and prop_rr < env_rr_max:
                prop_rr = min(env_rr_max, prop_rr + 2)
                rationale.append(
                    f"Compensating minute ventilation: Respiratory rate adjusted to {prop_rr} bpm."
                )

        elif prop_vt > max_vt:
            prop_vt = max_vt
            rationale.append(f"Capping tidal volume to disease-specific {env_vt_max_kg:.1f} mL/kg PBW ({prop_vt:.0f} mL).")

        # --- C. PREDICTIVE DETERIORATION PREEMPTIVE ADJUSTMENT ---
        if predicted_risk >= 0.65 and urgency in ["HIGH", "CRITICAL"]:
            rationale.append(
                f"AI Model predicts high deterioration risk ({predicted_risk:.1%}) within 4-6h. "
                "Enforcing preemptive protective lung stability."
            )
            if prop_peep < min(8.0, env_peep_max):
                prop_peep = min(env_peep_max, prop_peep + 2.0)
                rationale.append(
                    "Preemptively stabilizing functional residual capacity with PEEP set to 8.0 cmH2O."
                )

        # --- D. APPLY HARD BOUNDS & RATE-OF-CHANGE LIMITS ---
        prop_fio2 = float(np.clip(prop_fio2, c.min_fio2, c.max_fio2))
        prop_peep = float(np.clip(prop_peep, env_peep_min, env_peep_max))
        prop_vt = float(np.clip(prop_vt, min_vt, max_vt))
        prop_rr = int(np.clip(prop_rr, 10, 32))

        prop_fio2, prop_peep, prop_vt, prop_rr, rate_notes = apply_rate_of_change_limits(
            current_settings=current_settings,
            proposed_fio2=prop_fio2,
            proposed_peep=prop_peep,
            proposed_vt=prop_vt,
            proposed_rr=prop_rr,
            constraints=c,
        )
        rationale.extend(rate_notes)

        # --- E. SAFETY CONSTRAINT AUDIT ---
        checks = self._audit_safety_checks(
            current_settings, prop_fio2, prop_peep, prop_vt, pbw_kg, plateau_p
        )
        all_passed = all(checks.values())

        setting_deltas = {
            "delta_fio2": round(prop_fio2 - current_settings.fio2, 3),
            "delta_peep": round(prop_peep - current_settings.peep, 1),
            "delta_tidal_volume_ml": round(prop_vt - current_settings.tidal_volume_ml, 1),
            "delta_respiratory_rate": int(prop_rr - current_settings.respiratory_rate),
        }

        if active_mode == SupervisionMode.AUTONOMOUS:
            requires_approval = (urgency in ["HIGH", "CRITICAL"]) or (not all_passed)
        else:
            requires_approval = (
                urgency in ["MODERATE", "HIGH", "CRITICAL"]
                or any(abs(v) > 0 for v in setting_deltas.values())
                or (not all_passed)
            )

        return AdjustmentRecommendation(
            current_settings=asdict(current_settings),
            proposed_settings={
                "fio2": round(prop_fio2, 2),
                "peep": round(prop_peep, 1),
                "tidal_volume_ml": round(prop_vt, 1),
                "respiratory_rate": int(prop_rr),
                "vt_per_kg_pbw": round(prop_vt / pbw_kg, 2),
                "mode": current_settings.mode,
            },
            setting_deltas=setting_deltas,
            predicted_risk=round(float(predicted_risk), 3),
            urgency_level=urgency,
            clinical_rationale=rationale
            if rationale
            else ["Patient stable within target parameters. Maintain current settings."],
            safety_checks=checks,
            all_safety_passed=all_passed,
            requires_clinician_approval=requires_approval,
            supervision_mode=active_mode.value,
            ml_predicted_settings=dict(ml_predicted_targets) if ml_predicted_targets else None,
            phenotype_envelope=dict(phenotype_envelope) if phenotype_envelope else None,
        )
