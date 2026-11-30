"""
Clinical Data Preprocessing Schemas & Validation Contracts.

Defines Pydantic models, physiological boundary constraints, cohort DataFrame
integrity checks, and zero-patient-leakage verification contracts for the
predictive and adaptive ventilator system.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Clinical physiological plausibility envelopes (min, max)
PHYSIOLOGICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "heart_rate": (20.0, 250.0),            # bpm
    "respiratory_rate": (4.0, 60.0),         # breaths/min
    "spo2": (50.0, 100.0),                   # %
    "mean_arterial_pressure": (20.0, 200.0), # mmHg
    "fio2": (0.21, 1.00),                    # fraction (0.21-1.0)
    "peep": (0.0, 35.0),                     # cmH2O
    "plateau_pressure": (5.0, 60.0),         # cmH2O
    "peak_insp_pressure": (5.0, 70.0),       # cmH2O
    "tidal_volume": (50.0, 1500.0),          # mL
    "minute_volume": (1.0, 40.0),            # L/min
    "pao2": (20.0, 600.0),                   # mmHg
    "paco2": (10.0, 150.0),                  # mmHg
    "ph": (6.80, 7.80),                      # pH units
    "lactate": (0.1, 30.0),                  # mmol/L
    "driving_pressure": (-5.0, 50.0),        # cmH2O
    "rox_index": (0.5, 60.0),                # (SpO2 / FiO2) / RR
    "age": (18.0, 120.0),                    # adult ICU population
    "pbw_kg": (25.0, 150.0),                 # predicted body weight
}

# Required columns for cohort modeling and evaluation
CORE_COHORT_COLUMNS = [
    "stay_id",
    "subject_id",
    "hour_from_intime",
    "heart_rate",
    "respiratory_rate",
    "spo2",
    "fio2",
    "peep",
    "tidal_volume",
]

TARGET_COLUMNS = [
    "instant_deterioration",
    "target_deterioration_lead",
]


class HourlyTelemetryRecord(BaseModel):
    """
    Pydantic schema representing a single hourly patient observation record.
    Enforces physiological ranges, type constraints, and clinical sanity checks.
    """
    model_config = ConfigDict(extra="ignore")

    # Identifiers & Temporal Coordinates
    stay_id: int = Field(..., description="Unique ICU admission encounter ID")
    subject_id: int = Field(..., description="Unique patient identifier")
    hadm_id: Optional[int] = Field(default=None, description="Hospital admission ID")
    hour_from_intime: int = Field(..., ge=0, description="Hours elapsed since ICU admission")

    # Vital Signs
    heart_rate: Optional[float] = Field(default=None, description="Heart rate in bpm")
    respiratory_rate: Optional[float] = Field(default=None, description="Respiratory rate in bpm")
    spo2: Optional[float] = Field(default=None, description="Oxygen saturation in %")
    mean_arterial_pressure: Optional[float] = Field(default=None, description="Mean arterial pressure in mmHg")

    # Ventilator Settings & Mechanics
    fio2: Optional[float] = Field(default=None, description="Fraction of inspired oxygen")
    peep: Optional[float] = Field(default=None, description="Positive end-expiratory pressure in cmH2O")
    tidal_volume: Optional[float] = Field(default=None, description="Tidal volume in mL")
    plateau_pressure: Optional[float] = Field(default=None, description="Plateau pressure in cmH2O")
    peak_insp_pressure: Optional[float] = Field(default=None, description="Peak inspiratory pressure in cmH2O")
    minute_volume: Optional[float] = Field(default=None, description="Minute ventilation in L/min")

    # Arterial Blood Gas Labs
    pao2: Optional[float] = Field(default=None, description="Arterial oxygen partial pressure in mmHg")
    paco2: Optional[float] = Field(default=None, description="Arterial CO2 partial pressure in mmHg")
    ph: Optional[float] = Field(default=None, description="Arterial pH")
    lactate: Optional[float] = Field(default=None, description="Arterial lactate in mmol/L")

    # Derived Clinical Indices
    driving_pressure: Optional[float] = Field(default=None, description="Driving pressure (Pplat - PEEP) in cmH2O")
    sf_ratio: Optional[float] = Field(default=None, description="SpO2 / FiO2 ratio")
    pf_ratio: Optional[float] = Field(default=None, description="PaO2 / FiO2 ratio")
    rox_index: Optional[float] = Field(default=None, description="ROX index ((SpO2/FiO2) / RR)")
    vt_per_kg_pbw: Optional[float] = Field(default=None, description="Tidal volume normalized to PBW (mL/kg)")

    # Demographics & Patient Constants
    age: Optional[float] = Field(default=None, description="Patient age at admission")
    gender: Optional[str] = Field(default=None, description="Patient gender (M/F)")
    pbw_kg: Optional[float] = Field(default=None, description="Predicted body weight in kg")

    # Supervised Targets
    instant_deterioration: Optional[int] = Field(default=None, description="Instant deterioration flag (0 or 1)")
    target_deterioration_lead: Optional[int] = Field(default=None, description="Forward lead deterioration target (0 or 1)")

    @field_validator("spo2", mode="after")
    @classmethod
    def validate_spo2_bounds(cls, val: Optional[float]) -> Optional[float]:
        if val is not None and not (PHYSIOLOGICAL_BOUNDS["spo2"][0] <= val <= PHYSIOLOGICAL_BOUNDS["spo2"][1]):
            raise ValueError(f"SpO2 out of physiological bounds (50-100%): {val}")
        return val

    @field_validator("fio2", mode="after")
    @classmethod
    def validate_fio2_bounds(cls, val: Optional[float]) -> Optional[float]:
        if val is not None and not (PHYSIOLOGICAL_BOUNDS["fio2"][0] <= val <= PHYSIOLOGICAL_BOUNDS["fio2"][1]):
            raise ValueError(f"FiO2 out of physiological bounds (0.21-1.0): {val}")
        return val

    @field_validator("ph", mode="after")
    @classmethod
    def validate_ph_bounds(cls, val: Optional[float]) -> Optional[float]:
        if val is not None and not (PHYSIOLOGICAL_BOUNDS["ph"][0] <= val <= PHYSIOLOGICAL_BOUNDS["ph"][1]):
            raise ValueError(f"Arterial pH out of physiological bounds (6.80-7.80): {val}")
        return val

    @field_validator("tidal_volume", mode="after")
    @classmethod
    def validate_tidal_volume_bounds(cls, val: Optional[float]) -> Optional[float]:
        if val is not None and not (PHYSIOLOGICAL_BOUNDS["tidal_volume"][0] <= val <= PHYSIOLOGICAL_BOUNDS["tidal_volume"][1]):
            raise ValueError(f"Tidal volume out of physiological bounds (50-1500 mL): {val}")
        return val

    @field_validator("heart_rate", mode="after")
    @classmethod
    def validate_heart_rate_bounds(cls, val: Optional[float]) -> Optional[float]:
        if val is not None and not (PHYSIOLOGICAL_BOUNDS["heart_rate"][0] <= val <= PHYSIOLOGICAL_BOUNDS["heart_rate"][1]):
            raise ValueError(f"Heart rate out of physiological bounds (20-250 bpm): {val}")
        return val


def validate_telemetry_dict(record_dict: Dict[str, Any]) -> Tuple[bool, Optional[HourlyTelemetryRecord], List[str]]:
    """
    Validates a single telemetry dictionary against HourlyTelemetryRecord.
    Returns (success, parsed_model_or_none, error_messages).
    """
    errors: List[str] = []
    try:
        model = HourlyTelemetryRecord(**record_dict)
        return True, model, []
    except Exception as exc:
        errors.append(str(exc))
        return False, None, errors


def validate_cohort_dataframe(
    df: pd.DataFrame,
    require_targets: bool = True,
    strict_bounds: bool = False
) -> Tuple[bool, Dict[str, Any]]:
    """
    Evaluates a pandas DataFrame cohort against clinical schema contracts:
    1. Required core columns present.
    2. Temporal chronological ordering within every ICU stay (no negative time jumps).
    3. Physiological outlier rates.
    4. Completeness and stay balance metrics.

    Returns:
        (is_valid, summary_report_dict)
    """
    report: Dict[str, Any] = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "total_rows": len(df),
        "unique_stays": 0,
        "unique_patients": 0,
        "missing_required_columns": [],
        "outlier_counts": {},
    }

    if df.empty:
        report["valid"] = False
        report["errors"].append("Input DataFrame is empty.")
        return False, report

    # 1. Column presence check
    expected_cols = list(CORE_COHORT_COLUMNS)
    if require_targets:
        expected_cols.extend(TARGET_COLUMNS)

    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        report["valid"] = False
        report["missing_required_columns"] = missing_cols
        report["errors"].append(f"Missing required cohort columns: {missing_cols}")

    report["unique_stays"] = int(df["stay_id"].nunique()) if "stay_id" in df.columns else 0
    report["unique_patients"] = int(df["subject_id"].nunique()) if "subject_id" in df.columns else 0

    # 2. Chronological step consistency check per ICU stay
    if "stay_id" in df.columns and "hour_from_intime" in df.columns:
        for stay_id, group in df.groupby("stay_id"):
            hours = group["hour_from_intime"].tolist()
            if not all(hours[i] <= hours[i + 1] for i in range(len(hours) - 1)):
                report["valid"] = False
                report["errors"].append(
                    f"Temporal sequence violation in stay {stay_id}: hours are not chronologically monotonically increasing."
                )
                break

    # 3. Physiological plausibility check
    outlier_counts: Dict[str, int] = {}
    for param, (low, high) in PHYSIOLOGICAL_BOUNDS.items():
        if param in df.columns:
            non_null = df[param].dropna()
            outliers = int(((non_null < low) | (non_null > high)).sum())
            if outliers > 0:
                outlier_counts[param] = outliers
                if strict_bounds:
                    report["valid"] = False
                    report["errors"].append(
                        f"Parameter {param} contains {outliers} values outside bounds [{low}, {high}]."
                    )
                else:
                    report["warnings"].append(
                        f"Parameter {param} contains {outliers} values outside bounds [{low}, {high}]."
                    )

    report["outlier_counts"] = outlier_counts

    if len(report["errors"]) > 0:
        report["valid"] = False

    return report["valid"], report


def validate_zero_patient_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame
) -> Tuple[bool, int, Set[int]]:
    """
    Strictly verifies that no patient subject_id exists in both train and validation splits.
    Returns (is_leakage_free, overlap_count, overlapping_subject_ids).
    """
    if "subject_id" not in train_df.columns or "subject_id" not in val_df.columns:
        raise KeyError("Both train_df and val_df must contain 'subject_id' column.")

    train_subjects = set(train_df["subject_id"].dropna().unique())
    val_subjects = set(val_df["subject_id"].dropna().unique())

    overlap = train_subjects.intersection(val_subjects)
    is_clean = len(overlap) == 0

    return is_clean, len(overlap), overlap
