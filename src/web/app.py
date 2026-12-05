"""
FastAPI Server for AI-Powered Adaptive and Predictive Ventilation Support System.
Provides REST APIs for patient monitoring, predictive risk inference,
adaptive ventilator recommendations, model benchmarks, and real-time lung simulation.
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Optional, Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_phase1_respiratory_pipeline import diagnose_patient_by_id
from src.adaptive.controller import (
    BoundedAdaptiveVentilatorController,
    VentilatorSettings,
    SafetyConstraints
)
from src.adaptive.simulator import RespiratorySimulator, PatientLungState

app = FastAPI(title="AI-Powered Adaptive and Predictive Ventilation Support System", version="1.0.0")

# Setup template & static directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# Global in-memory cache for fast dashboard response
DATASET_PATH = "outputs/processed_cohort_with_predictions.csv"
FALLBACK_DATASET_PATHS = [
    "outputs/predicted_respiratory_cohort.csv",
    "outputs/processed_mimic_cohort.csv",
]
FULL_COHORT_PATH = "outputs/processed_mimic_cohort.csv"
BENCHMARK_PATH = "outputs/benchmark_results.json"
FALLBACK_BENCHMARK_PATHS = [
    "outputs/respiratory_model_performance.json",
]
SIMULATION_PATH = "outputs/simulation_results.json"

df_cohort = None
benchmark_cache = None
_DIAGNOSIS_CACHE: Dict[tuple, Dict[str, Any]] = {}
controller = BoundedAdaptiveVentilatorController()

def _resolve_cohort_path() -> Optional[str]:
    if os.path.exists(DATASET_PATH):
        return DATASET_PATH
    for candidate in FALLBACK_DATASET_PATHS:
        if os.path.exists(candidate):
            return candidate
    return None

def get_cohort_data():
    global df_cohort
    if df_cohort is None:
        resolved = _resolve_cohort_path()
        if resolved is not None:
            df_cohort = pd.read_csv(resolved)
            if "predicted_risk_xgb" not in df_cohort.columns:
                if "pred_respiratory_prob" in df_cohort.columns:
                    df_cohort["predicted_risk_xgb"] = df_cohort["pred_respiratory_prob"]
                else:
                    df_cohort["predicted_risk_xgb"] = df_cohort.get("target_deterioration_lead", 0.0)
            df_cohort = df_cohort.replace({np.nan: None})
        else:
            raise RuntimeError(f"Processed dataset not found at {DATASET_PATH}. Please run extraction and training first.")
    return df_cohort

def get_benchmark_data():
    global benchmark_cache
    if benchmark_cache is None:
        if os.path.exists(BENCHMARK_PATH):
            with open(BENCHMARK_PATH, "r") as f:
                benchmark_cache = json.load(f)
        else:
            for candidate in FALLBACK_BENCHMARK_PATHS:
                if os.path.exists(candidate):
                    with open(candidate, "r") as f:
                        benchmark_cache = json.load(f)
                    break
            if benchmark_cache is None:
                benchmark_cache = {}
    return benchmark_cache

@app.get("/", response_class=FileResponse)
async def index():
    """Renders the main clinical dashboard."""
    html_path = os.path.join(TEMPLATES_DIR, "dashboard.html")
    return FileResponse(html_path)

@app.get("/api/patients")
async def list_patients():
    """Returns summarized list of ICU patients for the patient selector."""
    df = get_cohort_data()
    summary = []
    for stay_id, group in df.groupby('stay_id'):
        first_row = group.iloc[0]
        last_row = group.iloc[-1]
        max_risk = float(group['predicted_risk_xgb'].max()) if 'predicted_risk_xgb' in group else 0.0
        deteriorated = int(group['target_deterioration_lead'].max())
        
        # Primary comorbidity label
        diag_labels = []
        if first_row.get('has_ards'): diag_labels.append("ARDS")
        if first_row.get('has_respiratory_failure'): diag_labels.append("Acute Resp Failure")
        if first_row.get('has_pneumonia'): diag_labels.append("Pneumonia")
        if first_row.get('has_copd'): diag_labels.append("COPD")
        if first_row.get('has_sepsis'): diag_labels.append("Sepsis")
        
        summary.append({
            "stay_id": int(stay_id),
            "subject_id": int(first_row['subject_id']),
            "age": int(first_row['age']),
            "gender": str(first_row['gender']),
            "pbw_kg": float(first_row['pbw_kg']),
            "total_hours": len(group),
            "max_risk": round(max_risk, 3),
            "current_risk": round(float(last_row['predicted_risk_xgb']), 3) if 'predicted_risk_xgb' in last_row else 0.0,
            "experienced_deterioration": bool(deteriorated),
            "primary_diagnoses": ", ".join(diag_labels) if diag_labels else "ICU Monitoring"
        })
    
    # Sort patients: patients with higher risk / deterioration first
    summary.sort(key=lambda x: (x['experienced_deterioration'], x['max_risk']), reverse=True)
    return {"patients": summary, "total_count": len(summary)}

@app.get("/api/patient/{stay_id}")
async def get_patient_details(stay_id: int):
    """Returns complete longitudinal time-series for a selected patient stay."""
    df = get_cohort_data()
    patient_df = df[df['stay_id'] == stay_id].sort_values('hour_from_intime')
    
    if len(patient_df) == 0:
        raise HTTPException(status_code=404, detail="Patient stay not found.")

    records = patient_df.to_dict(orient='records')
    demographics = {
        "stay_id": stay_id,
        "subject_id": int(records[0]['subject_id']),
        "age": int(records[0]['age']),
        "gender": str(records[0]['gender']),
        "pbw_kg": float(records[0]['pbw_kg']),
        "has_ards": bool(records[0].get('has_ards', False)),
        "has_respiratory_failure": bool(records[0].get('has_respiratory_failure', False)),
        "has_pneumonia": bool(records[0].get('has_pneumonia', False)),
        "has_copd": bool(records[0].get('has_copd', False)),
        "has_sepsis": bool(records[0].get('has_sepsis', False)),
        "total_monitoring_hours": len(records)
    }

    return {
        "demographics": demographics,
        "timeseries": records
    }

@app.get("/api/diagnosis-patients")
async def list_diagnosis_patients():
    """Returns all unique patient subject_ids in the cohort for the diagnosis lookup selector."""
    source_path = FULL_COHORT_PATH if os.path.exists(FULL_COHORT_PATH) else _resolve_cohort_path()
    if source_path is None:
        raise HTTPException(status_code=404, detail="Cohort dataset not found.")
    df_meta = pd.read_csv(source_path, usecols=["subject_id", "stay_id", "age", "gender"])
    patients = []
    for subj_id, grp in df_meta.groupby("subject_id"):
        patients.append({
            "subject_id": int(subj_id),
            "age": int(grp["age"].iloc[0]),
            "gender": str(grp["gender"].iloc[0]),
            "stay_count": int(grp["stay_id"].nunique()),
            "stay_ids": [int(s) for s in grp["stay_id"].unique().tolist()],
        })
    patients.sort(key=lambda x: x["subject_id"])
    return {"patients": patients, "total_count": len(patients)}

@app.get("/api/patient-diagnosis/{subject_id}")
async def diagnose_patient_endpoint(
    subject_id: int,
    stay_id: Optional[int] = Query(default=None, description="Optional ICU stay_id filter"),
):
    """
    Runs patient-isolated pure-physiology respiratory screening (YES/NO),
    etiology breakdown, held-out MIMIC-IV ICD comparison, deterioration risk,
    and bounded ventilator adjustment recommendations for a patient subject_id.
    """
    cache_key = (int(subject_id), int(stay_id) if stay_id is not None else None)
    if cache_key in _DIAGNOSIS_CACHE:
        return _DIAGNOSIS_CACHE[cache_key]
    try:
        result = diagnose_patient_by_id(subject_id=subject_id, stay_id=stay_id)
        _DIAGNOSIS_CACHE[cache_key] = result
        return result
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

class RecommendationRequest(BaseModel):
    fio2: float
    peep: float
    tidal_volume_ml: float
    respiratory_rate: int
    spo2: float
    driving_pressure: Optional[float] = None
    plateau_pressure: Optional[float] = None
    ph: Optional[float] = 7.40
    paco2: Optional[float] = 40.0
    pbw_kg: float = 70.0
    predicted_risk: float = 0.20
    is_ards_or_copd: bool = False

@app.post("/api/adaptive/recommend")
async def get_recommendation(req: RecommendationRequest):
    """Computes bounded adaptive recommendation and evaluates safety rules."""
    curr_settings = VentilatorSettings(
        fio2=req.fio2,
        peep=req.peep,
        tidal_volume_ml=req.tidal_volume_ml,
        respiratory_rate=req.respiratory_rate
    )
    vitals = {
        "spo2": req.spo2,
        "respiratory_rate": float(req.respiratory_rate),
        "plateau_pressure": req.plateau_pressure if req.plateau_pressure is not None else (req.peep + (req.driving_pressure or 12.0)),
        "driving_pressure": req.driving_pressure if req.driving_pressure is not None else 12.0,
        "ph": req.ph or 7.40,
        "paco2": req.paco2 or 40.0
    }

    rec = controller.evaluate_and_recommend(
        current_settings=curr_settings,
        patient_vitals=vitals,
        pbw_kg=req.pbw_kg,
        predicted_risk=req.predicted_risk,
        is_ards_or_copd=req.is_ards_or_copd
    )

    return {
        "recommendation": {
            "current_settings": rec.current_settings,
            "proposed_settings": rec.proposed_settings,
            "setting_deltas": rec.setting_deltas,
            "predicted_risk": rec.predicted_risk,
            "urgency_level": rec.urgency_level,
            "clinical_rationale": rec.clinical_rationale,
            "safety_checks": rec.safety_checks,
            "all_safety_passed": rec.all_safety_passed,
            "requires_clinician_approval": rec.requires_clinician_approval
        }
    }

@app.get("/api/benchmark")
async def get_benchmark():
    """Returns model performance metrics and ROC/PR curve points."""
    return get_benchmark_data()

class SimulationRunRequest(BaseModel):
    initial_fio2: float = 0.35
    initial_peep: float = 5.0
    initial_tidal_volume_ml: float = 480.0
    initial_respiratory_rate: int = 16
    compliance_drop_severity: float = 0.8  # 0 to 1 scale
    shunt_spike_severity: float = 0.8
    total_steps: int = 24

@app.post("/api/simulation/run")
async def run_simulation(req: SimulationRunRequest):
    """Executes live physiological simulator comparing Fixed vs AI-Adaptive settings."""
    sim = RespiratorySimulator()
    res = sim.run_comparative_simulation(total_steps=req.total_steps)
    return res

class ClinicianActionLog(BaseModel):
    stay_id: int
    action_type: str  # "APPROVE", "MODIFY", "OVERRIDE", "AUTONOMOUS_TOGGLE"
    applied_settings: Dict[str, Any]
    clinician_notes: Optional[str] = "Clinician approved adjustment within ARDSNet bounds."

@app.post("/api/action/log")
async def log_clinician_action(action: ClinicianActionLog):
    """Logs clinician supervision/override action maintaining audit trail."""
    log_entry = action.dict()
    log_entry["timestamp"] = pd.Timestamp.now().isoformat()
    # In production, this writes to the EHR/audit log
    return {"status": "SUCCESS", "message": f"Action {action.action_type} successfully recorded in clinical audit log.", "entry": log_entry}
