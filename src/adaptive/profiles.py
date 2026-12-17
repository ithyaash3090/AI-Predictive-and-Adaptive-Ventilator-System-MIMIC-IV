"""
Patient Physiological Profile Generator for Closed-Loop Ventilator Simulation.

Defines validated respiratory mechanics and gas-exchange preset profiles
(Normal, ARDS, COPD, Severe Hypoxemia) for bedside physiological simulation
and adaptive controller evaluation.

Assigned for Week 9 Task 9.3 (Issue #223) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Optional, Tuple, Union

from src.adaptive.simulator import PatientLungState

# Clinical physiological validation bounds: field_name -> (min_val, max_val, units)
_PROFILE_FIELD_BOUNDS: Dict[str, Tuple[float, float, str]] = {
    "compliance_ml_cmh2o": (10.0, 120.0, "mL/cmH2O"),
    "airway_resistance": (1.0, 50.0, "cmH2O/(L/s)"),
    "shunt_fraction_base": (0.02, 0.65, "fraction"),
    "baseline_paco2_mmhg": (15.0, 120.0, "mmHg"),
    "pbw_kg": (25.0, 200.0, "kg"),
    "dead_space_ml": (50.0, 450.0, "mL"),
    "hb_g_dl": (4.0, 22.0, "g/dL"),
    "svo2": (0.20, 0.90, "fraction"),
    "vco2_ml_min": (80.0, 600.0, "mL/min"),
    "hco3_meq_l": (8.0, 50.0, "mEq/L"),
}


def _validate_bounded_float(field_name: str, value: Any, min_val: float, max_val: float, units: str) -> float:
    """Validate that a physiological field is a finite real number within safe bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a numeric value in [{min_val}, {max_val}] {units}, got {value!r}.")
    numeric = float(value)
    if not math.isfinite(numeric) or not (min_val <= numeric <= max_val):
        raise ValueError(
            f"{field_name} out of physiological bounds [{min_val}, {max_val}] {units}: got {numeric}."
        )
    return numeric


def _normalize_profile_key(name: Any) -> str:
    """Normalize a requested profile name into a canonical registry lookup key."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Profile name must be a non-empty string.")
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


@dataclass
class PatientPhysiologicalProfile:
    """Validated patient respiratory mechanics and gas-exchange simulation profile."""

    name: str
    compliance_ml_cmh2o: float
    airway_resistance: float
    shunt_fraction_base: float
    baseline_paco2_mmhg: float
    pbw_kg: float = 70.0
    dead_space_ml: float = 150.0
    hb_g_dl: float = 12.0
    svo2: float = 0.68
    vco2_ml_min: float = 220.0
    hco3_meq_l: float = 24.0
    is_ards_or_copd: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Profile 'name' must be a non-empty string.")
        self.name = self.name.strip()

        if not isinstance(self.is_ards_or_copd, bool):
            raise ValueError("Profile 'is_ards_or_copd' must be a boolean.")

        for field_name, (min_val, max_val, units) in _PROFILE_FIELD_BOUNDS.items():
            validated = _validate_bounded_float(
                field_name, getattr(self, field_name), min_val, max_val, units
            )
            setattr(self, field_name, validated)

    @property
    def compliance(self) -> float:
        """Respiratory system compliance (mL/cmH2O)."""
        return self.compliance_ml_cmh2o

    @property
    def resistance(self) -> float:
        """Airway resistance (cmH2O/(L/s))."""
        return self.airway_resistance

    @property
    def shunt_fraction(self) -> float:
        """Baseline intrapulmonary shunt fraction (Qs/Qt)."""
        return self.shunt_fraction_base

    @property
    def baseline_paco2(self) -> float:
        """Baseline arterial partial pressure of CO2 (mmHg)."""
        return self.baseline_paco2_mmhg

    def to_lung_state(self) -> PatientLungState:
        """Convert profile into a simulator-compatible PatientLungState instance."""
        return PatientLungState(
            compliance_ml_cmh2o=self.compliance_ml_cmh2o,
            airway_resistance=self.airway_resistance,
            shunt_fraction_base=self.shunt_fraction_base,
            dead_space_ml=self.dead_space_ml,
            hb_g_dl=self.hb_g_dl,
            svo2=self.svo2,
            vco2_ml_min=self.vco2_ml_min,
            hco3_meq_l=self.hco3_meq_l,
            pbw_kg=self.pbw_kg,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize physiological profile parameters to dictionary."""
        return asdict(self)


_PRESET_REGISTRY: Dict[str, PatientPhysiologicalProfile] = {
    "normal": PatientPhysiologicalProfile(
        name="Normal",
        compliance_ml_cmh2o=60.0,
        airway_resistance=6.0,
        shunt_fraction_base=0.08,
        baseline_paco2_mmhg=40.0,
        pbw_kg=70.0,
        dead_space_ml=140.0,
        hb_g_dl=13.0,
        svo2=0.72,
        vco2_ml_min=220.0,
        hco3_meq_l=24.0,
        is_ards_or_copd=False,
        description="Healthy post-operative mechanically ventilated adult lung baseline.",
    ),
    "ards": PatientPhysiologicalProfile(
        name="ARDS",
        compliance_ml_cmh2o=26.0,
        airway_resistance=11.0,
        shunt_fraction_base=0.30,
        baseline_paco2_mmhg=46.0,
        pbw_kg=70.0,
        dead_space_ml=190.0,
        hb_g_dl=11.5,
        svo2=0.65,
        vco2_ml_min=230.0,
        hco3_meq_l=23.0,
        is_ards_or_copd=True,
        description="Acute Respiratory Distress Syndrome with stiff parenchyma and elevated shunt.",
    ),
    "copd": PatientPhysiologicalProfile(
        name="COPD",
        compliance_ml_cmh2o=68.0,
        airway_resistance=22.0,
        shunt_fraction_base=0.18,
        baseline_paco2_mmhg=56.0,
        pbw_kg=70.0,
        dead_space_ml=220.0,
        hb_g_dl=13.5,
        svo2=0.66,
        vco2_ml_min=235.0,
        hco3_meq_l=30.0,
        is_ards_or_copd=True,
        description="Chronic Obstructive Pulmonary Disease with high resistance and chronic hypercapnia.",
    ),
    "severe_hypoxemia": PatientPhysiologicalProfile(
        name="Severe Hypoxemia",
        compliance_ml_cmh2o=20.0,
        airway_resistance=14.0,
        shunt_fraction_base=0.45,
        baseline_paco2_mmhg=48.0,
        pbw_kg=70.0,
        dead_space_ml=210.0,
        hb_g_dl=11.0,
        svo2=0.58,
        vco2_ml_min=240.0,
        hco3_meq_l=22.0,
        is_ards_or_copd=True,
        description="Refractory hypoxemic respiratory failure with severe alveolar derecruitment.",
    ),
}


def get_physiological_profile(
    name: str,
    pbw_kg: Optional[float] = None,
) -> PatientPhysiologicalProfile:
    """
    Retrieve a validated physiological lung profile preset by name.

    Supports case-insensitive lookup across 'Normal', 'ARDS', 'COPD', and
    'Severe Hypoxemia' (with spaces or hyphens normalized to underscores),
    and optionally overrides Predicted Body Weight (pbw_kg) with full validation.
    """
    key = _normalize_profile_key(name)
    if key not in _PRESET_REGISTRY:
        available = ", ".join(_PRESET_REGISTRY.keys())
        raise ValueError(f"Unknown physiological profile '{name}'. Available presets: {available}.")

    preset = _PRESET_REGISTRY[key]
    if pbw_kg is not None:
        return replace(preset, pbw_kg=pbw_kg)
    return replace(preset)


def list_physiological_profiles(
    as_profiles: bool = False,
) -> Union[List[str], List[PatientPhysiologicalProfile]]:
    """
    Return all registered physiological profile keys (default) or validated copies
    of PatientPhysiologicalProfile instances when as_profiles=True.
    """
    if not isinstance(as_profiles, bool):
        raise ValueError(f"as_profiles must be a boolean, got {as_profiles!r}.")
    if as_profiles:
        return [replace(profile) for profile in _PRESET_REGISTRY.values()]
    return list(_PRESET_REGISTRY.keys())
