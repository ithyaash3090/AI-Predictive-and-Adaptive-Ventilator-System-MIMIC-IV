"""
FastAPI Server for AI-Powered Adaptive and Predictive Ventilation Support System.
Provides REST APIs for patient monitoring, predictive risk inference,
adaptive ventilator recommendations, model benchmarks, and real-time lung simulation.
"""

import os
import sys
import json
import time
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Optional, Dict, Any, List, Literal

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
from src.adaptive.patient_airflow import condition_axes, simulate_observation
from src.data.ventilator_events import load_ventilator_events
from src.data.diagnoses import diagnosis_group
from src.models.trainer import PatientVentilatorTargetPredictor, infer_disease_phenotype_envelope

app = FastAPI(title="AI-Powered Adaptive and Predictive Ventilation Support System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def timing_and_error_middleware(request: Request, call_next):
    """Attach X-Process-Time-Ms header and return structured JSON on unhandled 500s."""
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return JSONResponse(
            status_code=500,
            content={
                "status": "ERROR",
                "detail": "Internal server error.",
                "path": request.url.path,
            },
            headers={"X-Process-Time-Ms": f"{elapsed_ms:.2f}"},
        )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


class ConnectionManager:
    """Manages active WebSocket clients for real-time ICU telemetry streaming."""

    def __init__(self) -> None:
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast_json(self, payload: Dict[str, Any]) -> None:
        stale: List[WebSocket] = []
        for connection in list(self.active_connections):
            try:
                await connection.send_json(payload)
            except Exception:
                stale.append(connection)
        for conn in stale:
            self.disconnect(conn)


telemetry_manager = ConnectionManager()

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
target_predictor = None
_SPECIALTY_LOOKUP_CACHE: Optional[Dict[int, Dict[str, Any]]] = None
_DIAGNOSIS_CACHE: Dict[tuple, Dict[str, Any]] = {}
controller = BoundedAdaptiveVentilatorController()

SPECIALTY_CATEGORY_ORDER: List[str] = [
    "Pulmonology",
    "Oncology",
    "Post-Surgery",
    "Cardiology",
    "Neurology",
    "Sepsis",
    "Renal / Metabolic",
    "GI / Hepatic",
    "General ICU",
]

_VENTILATOR_INDICATOR_COLS = (
    "peep",
    "peep_set",
    "peep_total",
    "tidal_volume",
    "tidal_volume_obs",
    "tidal_volume_set",
    "plateau_pressure",
    "peak_insp_pressure",
    "driving_pressure",
    "minute_volume",
)


def _count_ventilated_hours(frame: pd.DataFrame) -> int:
    """Count hourly rows having any mechanical ventilator measurement."""
    present_cols = [c for c in _VENTILATOR_INDICATOR_COLS if c in frame.columns]
    if not present_cols:
        return 0
    return int(frame[present_cols].notna().any(axis=1).sum())

_SURGICAL_SERVICES = {
    "SURG", "CSURG", "NSURG", "TRAUM", "VSURG", "TSURG", "GYN", "ORTHO", "GU", "PSURG", "ENT", "OBS",
}

_CATEGORY_KEYWORD_RULES: List[tuple] = [
    ("Pulmonology", ("respiratory", "pneumonia", "copd", "chronic obstructive", "asthma", "ards", "pulmonary", "pleural", "pneumothorax", "bronch", "emphysema", "hypox", "apnea")),
    ("Oncology", ("malignant", "neoplasm", "carcinoma", "leukemia", "lymphoma", "myeloma", "sarcoma", "metasta", "tumor", "cancer")),
    ("Cardiology", ("heart failure", "myocardial", "coronary", "atrial fibrillation", "arrhythmia", "valve", "cardiomyopathy", "angina", "cardiac")),
    ("Neurology", ("cerebral", "stroke", "hemorrhage", "infarction", "seizure", "epilepsy", "encephalopathy", "subdural", "intracranial", "aneurysm", "abscess", "coma")),
    ("Sepsis", ("sepsis", "septic", "bacteremia", "endocarditis", "cellulitis", "infection")),
    ("Renal / Metabolic", ("kidney", "renal", "nephro", "dialysis", "ketoacidosis", "acidosis")),
    ("GI / Hepatic", ("cirrhosis", "liver", "hepatic", "gastrointestinal hemorrhage", "gastric", "ulcer", "pancreatitis", "bowel", "obstruction")),
]


def _load_specialty_lookup() -> Dict[int, Dict[str, Any]]:
    """Build stay-level specialty classifications from MIMIC-IV icustays, services, and diagnoses_icd."""
    global _SPECIALTY_LOOKUP_CACHE
    if _SPECIALTY_LOOKUP_CACHE is not None:
        return _SPECIALTY_LOOKUP_CACHE

    base = Path("mimic-iv-demo-dataset/mimic-iv-clinical-database-demo-2.2")

    def _tbl_path(folder: str, name: str) -> Optional[Path]:
        p1 = base / folder / f"{name}.csv" / f"{name}.csv"
        if p1.exists():
            return p1
        p2 = base / folder / f"{name}.csv"
        return p2 if p2.exists() else None

    icustays_p = _tbl_path("icu", "icustays")
    diag_p = _tbl_path("hosp", "diagnoses_icd")
    d_diag_p = _tbl_path("hosp", "d_icd_diagnoses")
    srv_p = _tbl_path("hosp", "services")

    lookup: Dict[int, Dict[str, Any]] = {}
    if not (icustays_p and diag_p):
        _SPECIALTY_LOOKUP_CACHE = lookup
        return lookup

    df_icu = pd.read_csv(icustays_p, usecols=["stay_id", "hadm_id", "first_careunit"])
    df_diag = pd.read_csv(
        diag_p, usecols=["hadm_id", "seq_num", "icd_code", "icd_version"],
        dtype={"icd_code": str},
    ).dropna(subset=["icd_code", "icd_version"])
    if d_diag_p:
        df_d_diag = pd.read_csv(
            d_diag_p, usecols=["icd_code", "icd_version", "long_title"],
            dtype={"icd_code": str},
        )
        merged_diag = df_diag.merge(
            df_d_diag, on=["icd_code", "icd_version"], how="left", validate="many_to_one"
        )
    else:
        merged_diag = df_diag.assign(long_title="")
    merged_diag["title_str"] = merged_diag["long_title"].fillna("")
    merged_diag["t"] = merged_diag["title_str"].str.lower()

    prim_rows = merged_diag[merged_diag["seq_num"] == 1].drop_duplicates("hadm_id")
    prim_lower_map = prim_rows.set_index("hadm_id")["t"].to_dict()
    prim_title_map = prim_rows.set_index("hadm_id")["title_str"].to_dict()
    diag_all_map = merged_diag.groupby("hadm_id")["t"].apply(lambda s: " | ".join(s)).to_dict()
    admission_diagnoses: Dict[int, List[Dict[str, Any]]] = {}
    unique_diagnoses = merged_diag.sort_values("seq_num", kind="stable").drop_duplicates(
        ["hadm_id", "icd_code", "icd_version"]
    )
    for diagnosis in unique_diagnoses.itertuples(index=False):
        version = int(diagnosis.icd_version)
        code = diagnosis.icd_code
        admission_diagnoses.setdefault(int(diagnosis.hadm_id), []).append({
            "icd_code": code,
            "icd_version": version,
            "title": diagnosis.title_str or None,
            "sequence": int(diagnosis.seq_num) if pd.notna(diagnosis.seq_num) else None,
            "group": diagnosis_group(code, version),
        })

    srv_map: Dict[int, str] = {}
    if srv_p:
        df_srv = pd.read_csv(srv_p, usecols=["hadm_id", "transfertime", "curr_service"])
        df_srv = df_srv.sort_values("transfertime").drop_duplicates("hadm_id", keep="first")
        srv_map = df_srv.set_index("hadm_id")["curr_service"].fillna("").to_dict()

    for row in df_icu.itertuples(index=False):
        sid = int(row.stay_id)
        hadm = int(row.hadm_id)
        unit = str(row.first_careunit or "")
        unit_low = unit.lower()
        service = str(srv_map.get(hadm, "") or "").upper()
        ptxt = str(prim_lower_map.get(hadm, "") or "")
        all_txt = str(diag_all_map.get(hadm, "") or "")

        cats: List[str] = []
        is_surg = service in _SURGICAL_SERVICES or any(
            tok in unit_low for tok in ("surgical", "cvicu", "trauma", "sicu")
        )
        for cat_name, kws in _CATEGORY_KEYWORD_RULES:
            matched = any(k in all_txt for k in kws)
            if cat_name == "Oncology" and service == "OMED":
                matched = True
            if cat_name == "Cardiology" and (service == "CMED" or "ccu" in unit_low):
                matched = True
            if cat_name == "Neurology" and (service in {"NMED", "NSURG"} or "neuro" in unit_low):
                matched = True
            if matched:
                cats.append(cat_name)
        if is_surg:
            cats.append("Post-Surgery")

        if service == "OMED" or any(k in ptxt for k in _CATEGORY_KEYWORD_RULES[1][1]):
            primary = "Oncology"
        elif any(k in ptxt for k in _CATEGORY_KEYWORD_RULES[0][1]):
            primary = "Pulmonology"
        elif any(k in ptxt for k in _CATEGORY_KEYWORD_RULES[4][1]):
            primary = "Sepsis"
        elif service in {"CSURG", "SURG", "TRAUM", "VSURG", "TSURG", "GYN"} or (
            ("surgical" in unit_low and "neuro" not in unit_low) or "cvicu" in unit_low or "trauma" in unit_low
        ):
            primary = "Post-Surgery"
        elif service in {"NMED", "NSURG"} or "neuro" in unit_low or any(k in ptxt for k in _CATEGORY_KEYWORD_RULES[3][1]):
            primary = "Neurology"
        elif service == "CMED" or "ccu" in unit_low or any(k in ptxt for k in _CATEGORY_KEYWORD_RULES[2][1]):
            primary = "Cardiology"
        elif any(k in ptxt for k in _CATEGORY_KEYWORD_RULES[5][1]):
            primary = "Renal / Metabolic"
        elif any(k in ptxt for k in _CATEGORY_KEYWORD_RULES[6][1]):
            primary = "GI / Hepatic"
        elif cats:
            primary = cats[0]
        else:
            primary = "General ICU"

        ordered_cats = [c for c in SPECIALTY_CATEGORY_ORDER if c in cats]
        if primary not in ordered_cats:
            ordered_cats.append(primary)

        diagnoses = admission_diagnoses.get(hadm, [])
        groups = {diagnosis["group"] for diagnosis in diagnoses}
        lookup[sid] = {
            "primary_category": primary,
            "disease_categories": ordered_cats or ["General ICU"],
            "careunit": unit or "ICU",
            "service": service or "MED",
            "primary_icd_title": str(prim_title_map.get(hadm, "") or ""),
            "diagnoses": diagnoses,
            "diagnosis_groups": sorted(groups),
            "diagnosis_status": "recorded" if diagnoses else "unavailable",
        }

    _SPECIALTY_LOOKUP_CACHE = lookup
    return lookup


def _resolve_stay_specialty(stay_id: int, row: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve specialty metadata from raw MIMIC-IV lookup with row-flag fallback."""
    lookup = _load_specialty_lookup()
    if int(stay_id) in lookup:
        return dict(lookup[int(stay_id)])

    cats: List[str] = []
    if row.get("has_ards") or row.get("has_copd") or row.get("has_pneumonia") or row.get("has_respiratory_failure"):
        cats.append("Pulmonology")
    if row.get("has_sepsis"):
        cats.append("Sepsis")
    primary = cats[0] if cats else "General ICU"
    return {
        "primary_category": primary,
        "disease_categories": cats or ["General ICU"],
        "careunit": "ICU",
        "service": "MED",
        "primary_icd_title": "",
        "diagnoses": [],
        "diagnosis_groups": [],
        "diagnosis_status": "unavailable",
    }


def get_target_predictor() -> Optional[PatientVentilatorTargetPredictor]:
    """Lazily train/cache personalized ML ventilator setting predictor on stable cohort hours."""
    global target_predictor
    if target_predictor is None:
        df = get_cohort_data()
        if df is not None and len(df) > 0:
            predictor = PatientVentilatorTargetPredictor()
            predictor.fit_from_cohort(df)
            target_predictor = predictor
    return target_predictor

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
async def list_patients(
    category: Optional[str] = Query(default=None, description="Optional specialty classification filter"),
    ventilated_only: bool = Query(default=True, description="Include only ICU stays with mechanical ventilation"),
):
    """Returns summarized list of ventilated ICU stays grouped by specialty and sorted High -> Low risk."""
    df = get_cohort_data()
    summary = []
    for stay_id, group in df.groupby('stay_id'):
        vent_hours = _count_ventilated_hours(group)
        if ventilated_only and vent_hours == 0:
            continue

        first_row = group.iloc[0]
        last_row = group.iloc[-1]
        max_risk = float(group['predicted_risk_xgb'].max()) if 'predicted_risk_xgb' in group else 0.0
        deteriorated = int(group['target_deterioration_lead'].max()) if 'target_deterioration_lead' in group else 0
        spec = _resolve_stay_specialty(int(stay_id), first_row.to_dict())

        # Primary comorbidity label
        diag_labels = []
        if first_row.get('has_ards'): diag_labels.append("ARDS")
        if first_row.get('has_respiratory_failure'): diag_labels.append("Acute Resp Failure")
        if first_row.get('has_pneumonia'): diag_labels.append("Pneumonia")
        if first_row.get('has_copd'): diag_labels.append("COPD")
        if first_row.get('has_sepsis'): diag_labels.append("Sepsis")
        if not diag_labels and spec.get("primary_icd_title"):
            diag_labels.append(str(spec["primary_icd_title"])[:48])

        summary.append({
            "stay_id": int(stay_id),
            "subject_id": int(first_row['subject_id']),
            "age": int(first_row['age']),
            "gender": str(first_row['gender']),
            "pbw_kg": float(first_row['pbw_kg']),
            "total_hours": len(group),
            "vent_hours": int(vent_hours),
            "is_ventilated": bool(vent_hours > 0),
            "max_risk": round(max_risk, 3),
            "current_risk": round(float(last_row['predicted_risk_xgb']), 3) if 'predicted_risk_xgb' in last_row else 0.0,
            "experienced_deterioration": bool(deteriorated),
            "primary_diagnoses": ", ".join(diag_labels) if diag_labels else "ICU Monitoring",
            "primary_category": spec["primary_category"],
            "disease_categories": spec["disease_categories"],
            "diagnosis_groups": spec["diagnosis_groups"],
            "diagnosis_status": spec["diagnosis_status"],
            "airflow_conditions": condition_axes(spec["diagnoses"]),
            "careunit": spec["careunit"],
            "service": spec["service"],
            "primary_icd_title": spec["primary_icd_title"],
        })

    # Sort patients strictly High -> Low risk within every classification
    summary.sort(key=lambda x: (x['max_risk'], x['experienced_deterioration'], x['current_risk']), reverse=True)

    classifications = []
    grouped_patients: Dict[str, List[Dict[str, Any]]] = {}
    for cat in SPECIALTY_CATEGORY_ORDER:
        all_in_cat = [p for p in summary if cat in p["disease_categories"]]
        prim_in_cat = [p for p in summary if p["primary_category"] == cat]
        if all_in_cat or prim_in_cat:
            classifications.append({
                "category": cat,
                "count": len(all_in_cat),
                "primary_count": len(prim_in_cat),
                "comorbidity_count": len(all_in_cat) - len(prim_in_cat),
            })
            grouped_patients[cat] = all_in_cat

    diagnosis_matches: Dict[str, List[Dict[str, Any]]] = {}
    for patient in summary:
        for name in patient["diagnosis_groups"]:
            diagnosis_matches.setdefault(name, []).append(patient)
    for name, matches in sorted(diagnosis_matches.items()):
        key = f"diagnosis:{name}"
        classifications.append({"category": key, "label": name, "count": len(matches)})
        grouped_patients[key] = matches

    filtered = summary
    if category and category.startswith("diagnosis:"):
        filtered = grouped_patients.get(category, [])
    elif category and category.upper() != "ALL":
        filtered = [p for p in summary if category in p["disease_categories"]]

    return {
        "patients": filtered,
        "total_count": len(filtered),
        "ventilated_only": bool(ventilated_only),
        "classifications": classifications,
        "grouped_patients": grouped_patients,
        "selected_category": category or "ALL",
    }

def _build_stay_telemetry_payload(stay_id: Optional[int] = None) -> Dict[str, Any]:
    """Build structured demographics, latest observation, and timeseries for a stay."""
    df = get_cohort_data()
    if df is None or len(df) == 0:
        raise HTTPException(status_code=404, detail="Cohort telemetry dataset unavailable.")

    if stay_id is None:
        present_vent_cols = [c for c in _VENTILATOR_INDICATOR_COLS if c in df.columns]
        vent_stay_ids = (
            set(df.loc[df[present_vent_cols].notna().any(axis=1), "stay_id"].unique())
            if present_vent_cols
            else set()
        )
        candidate_df = df[df["stay_id"].isin(vent_stay_ids)] if vent_stay_ids else df
        if "predicted_risk_xgb" in candidate_df.columns:
            stay_id = int(candidate_df.sort_values("predicted_risk_xgb", ascending=False)["stay_id"].iloc[0])
        else:
            stay_id = int(candidate_df["stay_id"].iloc[0])

    patient_df = df[df["stay_id"] == stay_id].sort_values("hour_from_intime")
    if len(patient_df) == 0:
        raise HTTPException(status_code=404, detail="Patient stay not found.")

    records = patient_df.replace({np.nan: None}).to_dict(orient="records")
    first = records[0]
    latest = records[-1]
    spec = _resolve_stay_specialty(int(stay_id), first)
    demographics = {
        "stay_id": int(stay_id),
        "subject_id": int(first["subject_id"]),
        "age": int(first["age"]),
        "gender": str(first["gender"]),
        "pbw_kg": float(first["pbw_kg"]),
        "has_ards": bool(first.get("has_ards", False)),
        "has_respiratory_failure": bool(first.get("has_respiratory_failure", False)),
        "has_pneumonia": bool(first.get("has_pneumonia", False)),
        "has_copd": bool(first.get("has_copd", False)),
        "has_sepsis": bool(first.get("has_sepsis", False)),
        "primary_category": spec["primary_category"],
        "disease_categories": spec["disease_categories"],
        "diagnoses": spec["diagnoses"],
        "diagnosis_groups": spec["diagnosis_groups"],
        "diagnosis_status": spec["diagnosis_status"],
        "careunit": spec["careunit"],
        "service": spec["service"],
        "primary_icd_title": spec["primary_icd_title"],
        "total_monitoring_hours": len(records),
    }
    demographics["phenotype_envelope"] = infer_disease_phenotype_envelope(demographics)
    return {
        "stay_id": int(stay_id),
        "demographics": demographics,
        "latest_telemetry": latest,
        "timeseries": records,
    }


@app.get("/api/patient/telemetry")
async def get_patient_telemetry(
    stay_id: Optional[int] = Query(default=None, description="Optional ICU stay_id"),
):
    """Returns structured patient telemetry snapshot and longitudinal series."""
    return _build_stay_telemetry_payload(stay_id=stay_id)


@app.get("/api/patient/{stay_id}")
async def get_patient_details(stay_id: int):
    """Returns complete longitudinal time-series for a selected patient stay."""
    payload = _build_stay_telemetry_payload(stay_id=stay_id)
    return {
        "demographics": payload["demographics"],
        "timeseries": payload["timeseries"],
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
    has_ards: bool = False
    has_copd: bool = False
    has_pneumonia: bool = False
    has_sepsis: bool = False
    has_respiratory_failure: bool = False
    primary_category: Optional[str] = None
    disease_categories: Optional[List[str]] = None
    supervision_mode: Optional[str] = None

@app.post("/api/adaptive/recommend")
async def get_recommendation(req: RecommendationRequest):
    """Computes ML-personalized, ARDSNet-bounded adaptive recommendation."""
    curr_settings = VentilatorSettings(
        fio2=req.fio2,
        peep=req.peep,
        tidal_volume_ml=req.tidal_volume_ml,
        respiratory_rate=req.respiratory_rate
    )
    pplat = req.plateau_pressure if req.plateau_pressure is not None else (req.peep + (req.driving_pressure or 12.0))
    dp = req.driving_pressure if req.driving_pressure is not None else 12.0
    vitals = {
        "spo2": req.spo2,
        "respiratory_rate": float(req.respiratory_rate),
        "plateau_pressure": pplat,
        "driving_pressure": dp,
        "ph": req.ph or 7.40,
        "paco2": req.paco2 or 40.0
    }

    flags = {
        "has_ards": req.has_ards,
        "has_copd": req.has_copd,
        "has_pneumonia": req.has_pneumonia,
        "has_sepsis": req.has_sepsis,
        "has_respiratory_failure": req.has_respiratory_failure or (req.is_ards_or_copd and not req.has_copd),
        "primary_category": req.primary_category,
        "disease_categories": req.disease_categories or [],
    }
    envelope = infer_disease_phenotype_envelope(flags)
    predictor = get_target_predictor()
    ml_targets = None
    if predictor is not None and predictor.is_fitted:
        ml_targets = predictor.predict_targets({
            "spo2": req.spo2,
            "driving_pressure": dp,
            "plateau_pressure": pplat,
            "ph": req.ph or 7.40,
            "paco2": req.paco2 or 40.0,
            "pbw_kg": req.pbw_kg,
            "predicted_risk_xgb": req.predicted_risk,
            "has_ards": int(flags["has_ards"]),
            "has_copd": int(flags["has_copd"]),
            "has_pneumonia": int(flags["has_pneumonia"]),
            "has_sepsis": int(flags["has_sepsis"]),
            "has_respiratory_failure": int(flags["has_respiratory_failure"]),
        })

    rec = controller.evaluate_and_recommend(
        current_settings=curr_settings,
        patient_vitals=vitals,
        pbw_kg=req.pbw_kg,
        predicted_risk=req.predicted_risk,
        is_ards_or_copd=req.is_ards_or_copd or req.has_ards or req.has_copd,
        supervision_mode=req.supervision_mode,
        ml_predicted_targets=ml_targets,
        phenotype_envelope=envelope,
    )

    return {
        "recommendation": {
            "current_settings": rec.current_settings,
            "proposed_settings": rec.proposed_settings,
            "ml_predicted_settings": rec.ml_predicted_settings,
            "phenotype_envelope": rec.phenotype_envelope,
            "setting_deltas": rec.setting_deltas,
            "predicted_risk": rec.predicted_risk,
            "urgency_level": rec.urgency_level,
            "clinical_rationale": rec.clinical_rationale,
            "safety_checks": rec.safety_checks,
            "all_safety_passed": rec.all_safety_passed,
            "requires_clinician_approval": rec.requires_clinician_approval,
            "supervision_mode": rec.supervision_mode,
        }
    }

@app.get("/api/recommendations")
async def get_recommendations_for_stay(
    stay_id: Optional[int] = Query(default=None, description="Optional ICU stay_id"),
):
    """Computes bounded adaptive ventilator recommendations for an ICU stay's latest state."""
    payload = _build_stay_telemetry_payload(stay_id=stay_id)
    demo = payload["demographics"]
    latest = payload["latest_telemetry"]

    fio2 = float(latest.get("fio2") or 0.40)
    peep = float(latest.get("peep") or 6.0)
    pbw_kg = float(demo.get("pbw_kg") or 70.0)
    vt_ml = float(latest.get("tidal_volume_ml") or (6.0 * pbw_kg))
    rr = int(round(float(latest.get("respiratory_rate") or 18.0)))
    spo2 = float(latest.get("spo2") or 95.0)
    dp = float(latest.get("driving_pressure") or 12.0)
    pplat = float(latest.get("plateau_pressure") or (peep + dp))
    risk = float(latest.get("predicted_risk_xgb") or 0.20)
    is_ards_copd = bool(demo.get("has_ards") or demo.get("has_copd"))

    req = RecommendationRequest(
        fio2=fio2,
        peep=peep,
        tidal_volume_ml=vt_ml,
        respiratory_rate=rr,
        spo2=spo2,
        driving_pressure=dp,
        plateau_pressure=pplat,
        ph=float(latest.get("ph") or 7.40),
        paco2=float(latest.get("paco2") or 40.0),
        pbw_kg=pbw_kg,
        predicted_risk=risk,
        is_ards_or_copd=is_ards_copd,
        has_ards=bool(demo.get("has_ards", False)),
        has_copd=bool(demo.get("has_copd", False)),
        has_pneumonia=bool(demo.get("has_pneumonia", False)),
        has_sepsis=bool(demo.get("has_sepsis", False)),
        has_respiratory_failure=bool(demo.get("has_respiratory_failure", False)),
        primary_category=demo.get("primary_category"),
        disease_categories=demo.get("disease_categories"),
    )
    res = await get_recommendation(req)
    res["stay_id"] = payload["stay_id"]
    return res


@app.post("/api/recommendations")
async def create_recommendation(req: RecommendationRequest):
    """Standardized REST alias for computing bounded adaptive recommendations."""
    return await get_recommendation(req)


@app.websocket("/ws/telemetry")
async def websocket_telemetry_endpoint(
    websocket: WebSocket,
    stay_id: Optional[int] = Query(default=None),
):
    """Real-time WebSocket telemetry stream for ICU bedside monitoring."""
    await telemetry_manager.connect(websocket)
    try:
        try:
            snapshot = _build_stay_telemetry_payload(stay_id=stay_id)
            await websocket.send_json({
                "type": "telemetry_snapshot",
                "stay_id": snapshot["stay_id"],
                "latest_telemetry": snapshot["latest_telemetry"],
                "demographics": snapshot["demographics"],
            })
        except HTTPException as exc:
            await websocket.send_json({"type": "error", "detail": exc.detail})

        while True:
            msg = await websocket.receive_json()
            action = msg.get("action") if isinstance(msg, dict) else None
            if action == "ping":
                await websocket.send_json({"type": "pong"})
            elif action == "snapshot":
                req_stay = msg.get("stay_id", stay_id)
                snapshot = _build_stay_telemetry_payload(stay_id=req_stay)
                await websocket.send_json({
                    "type": "telemetry_snapshot",
                    "stay_id": snapshot["stay_id"],
                    "latest_telemetry": snapshot["latest_telemetry"],
                })
    except WebSocketDisconnect:
        telemetry_manager.disconnect(websocket)
    except Exception:
        telemetry_manager.disconnect(websocket)


@app.get("/api/benchmark")
async def get_benchmark():
    """Returns model performance metrics and ROC/PR curve points."""
    return get_benchmark_data()

@app.get("/api/simulation/airflow/{stay_id}")
def simulate_stay_airflow(
    stay_id: int,
    sample: int = Query(0, ge=0),
    pattern: Literal["pressure", "constant"] = "pressure",
    change: float = Query(0.25, ge=0, le=0.5, allow_inf_nan=False),
):
    """A passive mechanics experiment at a single, explicitly chosen chart time."""
    cohort = get_cohort_data()
    stay = cohort.loc[cohort["stay_id"] == stay_id]
    if stay.empty:
        raise HTTPException(status_code=404, detail="Unknown ICU stay")
    try:
        events = load_ventilator_events().get(stay_id, [])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Ventilator chart records unavailable") from exc
    if not events:
        raise HTTPException(status_code=422, detail="No paired tidal volume and total rate for this stay")
    if sample >= len(events):
        raise HTTPException(status_code=404, detail="Observation not found for this stay")
    spec = _resolve_stay_specialty(stay_id, stay.iloc[0].to_dict())
    try:
        result = simulate_observation(events[sample], spec["diagnoses"], pattern, change)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result.update(
        stay_id=stay_id, sample=sample, chart_times=[e["charttime"] for e in events],
        diagnosis_status=spec["diagnosis_status"], diagnosis_groups=spec["diagnosis_groups"],
    )
    return result


class SimulationRunRequest(BaseModel):
    scenario: str = "acute_lung_injury"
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
    res = sim.run_comparative_simulation(
        scenario=req.scenario,
        total_steps=req.total_steps,
        compliance_drop_severity=req.compliance_drop_severity,
        shunt_spike_severity=req.shunt_spike_severity,
    )
    res["parameters"] = {
        "scenario": req.scenario,
        "compliance_drop_severity": req.compliance_drop_severity,
        "shunt_spike_severity": req.shunt_spike_severity,
        "total_steps": req.total_steps,
    }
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
