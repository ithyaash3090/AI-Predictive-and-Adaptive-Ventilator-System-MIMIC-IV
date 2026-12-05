"""
Phase 1 Complete End-to-End Respiratory Screening, Failure Prediction & Ventilator Control Pipeline.

Executes the full 3-stage architecture strictly using physiological, blood gas,
and ventilator parameters (zero ICD diagnosis elaboration inputs in X):
  Stage 1: Stay-level respiratory disease screening and etiology classification
           evaluated against held-out MIMIC-IV diagnoses_icd ground truth;
           exports detected cohort to outputs/predicted_respiratory_cohort.csv.
  Stage 2: Hourly acute respiratory failure / deterioration onset prediction
           benchmarked across Logistic Regression, Random Forest, LightGBM, and
           XGBoost under strict patient-level 5-fold GroupKFold.
  Stage 3: Closed-loop ARDSNet adaptive ventilator controller integration driven
           directly by predicted physiological deterioration probabilities.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from extract_respiratory_cohort import (
    DETAILED_ETIOLOGY_PRIORITY,
    classify_primary_respiratory_disease,
    extract_detailed_respiratory_diagnoses,
)
from src.adaptive.controller import BoundedAdaptiveVentilatorController, VentilatorSettings
from src.data.extractor import MimicIvExtractor
from src.data.schemas import validate_cohort_dataframe, validate_zero_patient_leakage
from src.models.trainer import PatientGroupKFoldSplitter

# Strict isolation: diagnosis elaborations and target leak columns never enter X
FORBIDDEN_FEATURE_COLUMNS = {
    "subject_id",
    "stay_id",
    "hadm_id",
    "timestamp",
    "gender",
    "primary_respiratory_etiology",
    "has_respiratory_failure",
    "has_ards",
    "has_pneumonia",
    "has_copd",
    "has_sepsis",
    "total_diagnoses",
    "is_respiratory_cohort",
    "instant_deterioration",
    "target_deterioration_lead",
    "deterioration_next_4h",
    "gt_is_respiratory",
    "gt_respiratory_etiology",
    "gt_etiology_group",
}

DEFAULT_FULL_COHORT = PROJECT_ROOT / "outputs" / "processed_mimic_cohort.csv"
DEFAULT_RESP_COHORT = PROJECT_ROOT / "outputs" / "respiratory_cohort.csv"
DEFAULT_PRED_RESP_OUT = PROJECT_ROOT / "outputs" / "predicted_respiratory_cohort.csv"
DEFAULT_JSON_OUT = PROJECT_ROOT / "outputs" / "phase1_respiratory_evaluation.json"
DEFAULT_MD_OUT = PROJECT_ROOT / "outputs" / "phase1_respiratory_report.md"


def extract_physiological_feature_columns(df: pd.DataFrame) -> List[str]:
    """Selects strictly physiological, blood-gas, ventilator, and demographic numeric columns."""
    cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in FORBIDDEN_FEATURE_COLUMNS
    ]
    for forbidden in ("has_respiratory_failure", "has_ards", "has_pneumonia", "has_copd", "instant_deterioration"):
        assert forbidden not in cols, f"Data leakage guard failed: '{forbidden}' in feature list."
    return cols


def consolidate_etiology_group(category: str) -> str:
    """Maps raw ICD keyword taxonomy into clinically coherent diagnostic phenotype groups."""
    if category in ("Acute Respiratory Failure", "ARDS"):
        return "Acute Resp Failure / ARDS"
    if category in ("COPD Exacerbation", "Asthma / Bronchospasm"):
        return "COPD / Obstructive Airway"
    if category == "Severe Pneumonia":
        return "Severe Pneumonia"
    if category == "Non-Respiratory":
        return "Non-Respiratory"
    return "Other Pulmonary Distress"


def attach_heldout_icd_ground_truth(
    df_full: pd.DataFrame,
    extractor: Optional[MimicIvExtractor] = None,
) -> pd.DataFrame:
    """
    Loads admission-level ICD diagnosis labels strictly as held-out evaluation ground truth.
    Never exposed to model feature matrices.
    """
    ext = extractor or MimicIvExtractor()
    diag = pd.read_csv(ext._csv_path(ext.hosp_dir, "diagnoses_icd"))
    d_diag = pd.read_csv(ext._csv_path(ext.hosp_dir, "d_icd_diagnoses"))

    matched = extract_detailed_respiratory_diagnoses(
        diag, d_diag, include_thoracic_malignancy=True
    )

    hadm_cat: Dict[Any, str] = {}
    for hid, grp in matched.groupby("hadm_id"):
        assigned = next(
            (p for p in DETAILED_ETIOLOGY_PRIORITY if p in grp["respiratory_category"].values),
            grp["respiratory_category"].iloc[0],
        )
        hadm_cat[hid] = assigned

    resp_hadms = set(matched["hadm_id"].unique())
    labeled = df_full.copy()
    labeled["gt_is_respiratory"] = labeled["hadm_id"].isin(resp_hadms).astype(int)
    labeled["gt_respiratory_etiology"] = labeled["hadm_id"].map(hadm_cat).fillna("Non-Respiratory")
    labeled["gt_etiology_group"] = labeled["gt_respiratory_etiology"].apply(consolidate_etiology_group)
    return labeled


def build_stay_level_physiological_matrix(
    df_labeled: pd.DataFrame,
    phys_cols: List[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Aggregates hourly clinical vitals and ventilator trajectories per stay into
    clinically meaningful stay-level physiological descriptors (zero ICD columns).
    """
    rows = []
    for stay_id, grp in df_labeled.groupby("stay_id"):
        row: Dict[str, Any] = {
            "stay_id": stay_id,
            "subject_id": int(grp["subject_id"].iloc[0]),
            "gt_is_respiratory": int(grp["gt_is_respiratory"].iloc[0]) if "gt_is_respiratory" in grp.columns else 0,
            "gt_etiology_group": grp["gt_etiology_group"].iloc[0] if "gt_etiology_group" in grp.columns else "Non-Respiratory",
            "stay_hours": int(len(grp)),
            "pct_hypoxemic_pf200": float((grp["pf_ratio"] <= 200).mean()) if "pf_ratio" in grp.columns else 0.0,
            "pct_hypoxemic_pf300": float((grp["pf_ratio"] <= 300).mean()) if "pf_ratio" in grp.columns else 0.0,
            "pct_sf_lt235": float((grp["sf_ratio"] < 235).mean()) if "sf_ratio" in grp.columns else 0.0,
            "pct_hypercapnia": float((grp["paco2"] > 45).mean()) if "paco2" in grp.columns else 0.0,
            "pct_acidosis": float((grp["ph"] < 7.35).mean()) if "ph" in grp.columns else 0.0,
            "pct_tachypnea": float((grp["respiratory_rate"] >= 24).mean()) if "respiratory_rate" in grp.columns else 0.0,
            "pct_high_fio2": float((grp["fio2"] >= 0.50).mean()) if "fio2" in grp.columns else 0.0,
            "pct_vent_active": float(grp["tidal_volume"].notna().mean()) if "tidal_volume" in grp.columns else 0.0,
            "pct_dp_gt14": float((grp["driving_pressure"] > 14).mean()) if "driving_pressure" in grp.columns else 0.0,
        }
        for col in phys_cols:
            vals = grp[col].dropna()
            row[f"{col}_mean"] = float(vals.mean()) if len(vals) > 0 else np.nan
            row[f"{col}_max"] = float(vals.max()) if len(vals) > 0 else np.nan
            row[f"{col}_min"] = float(vals.min()) if len(vals) > 0 else np.nan
            row[f"{col}_std"] = float(vals.std()) if len(vals) > 1 else 0.0
        rows.append(row)

    stay_df = pd.DataFrame(rows)
    meta = {"stay_id", "subject_id", "gt_is_respiratory", "gt_etiology_group"}
    feat_cols = [c for c in stay_df.columns if c not in meta]
    return stay_df, feat_cols


def evaluate_stage1_disease_screening(
    stay_df: pd.DataFrame,
    feat_cols: List[str],
    n_splits: int = 5,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Runs patient-isolated 5-fold GroupKFold CV for:
      1A. Binary Screening (Respiratory Disease vs Non-Respiratory)
      1B. Multi-Class Etiology Classification (vs held-out ICD diagnosis groups)
    Returns (metrics_summary, stay_df_with_oof_predictions).
    """
    splitter = PatientGroupKFoldSplitter(n_splits=n_splits)
    splits = splitter.split(stay_df, group_col="subject_id", n_splits=n_splits)

    X = stay_df[feat_cols].values
    y_bin = stay_df["gt_is_respiratory"].values

    binary_models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=0.1, random_state=42),
        ),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
        "LightGBM": lgb.LGBMClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1),
        "XGBoost": xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric="logloss"),
    }

    binary_results: Dict[str, Any] = {}
    oof_bin_probs: Dict[str, np.ndarray] = {}

    for name, estimator in binary_models.items():
        fold_accs, fold_aurocs, fold_f1s = [], [], []
        probs_all = np.zeros(len(stay_df), dtype=float)
        for tr_idx, val_idx in splits:
            clean, overlap_cnt, _ = validate_zero_patient_leakage(stay_df.iloc[tr_idx], stay_df.iloc[val_idx])
            assert clean and overlap_cnt == 0

            imputer = SimpleImputer(strategy="median")
            X_tr = imputer.fit_transform(X[tr_idx])
            X_va = imputer.transform(X[val_idx])

            estimator.fit(X_tr, y_bin[tr_idx])
            probs = estimator.predict_proba(X_va)[:, 1]
            preds = (probs >= 0.5).astype(int)
            probs_all[val_idx] = probs

            fold_accs.append(accuracy_score(y_bin[val_idx], preds))
            if len(np.unique(y_bin[val_idx])) > 1:
                fold_aurocs.append(roc_auc_score(y_bin[val_idx], probs))
            fold_f1s.append(f1_score(y_bin[val_idx], preds, zero_division=0))

        oof_preds = (probs_all >= 0.5).astype(int)
        cm = confusion_matrix(y_bin, oof_preds, labels=[0, 1]).tolist()
        binary_results[name] = {
            "accuracy": float(np.mean(fold_accs)),
            "auroc": float(np.mean(fold_aurocs)) if fold_aurocs else 0.5,
            "f1": float(np.mean(fold_f1s)),
            "oof_accuracy": float(accuracy_score(y_bin, oof_preds)),
            "oof_auroc": float(roc_auc_score(y_bin, probs_all)) if len(np.unique(y_bin)) > 1 else 0.5,
            "confusion_matrix": cm,
        }
        oof_bin_probs[name] = probs_all

    # Select top AUROC model for downstream predicted cohort tagging
    best_bin_name = max(binary_results, key=lambda k: binary_results[k]["auroc"])

    # Stage 1B: Multi-class respiratory etiology classification vs held-out ICD groups
    le = LabelEncoder()
    y_multi = le.fit_transform(stay_df["gt_etiology_group"])
    multi_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        random_state=42,
    )
    oof_multi = np.zeros_like(y_multi)
    for tr_idx, val_idx in splits:
        imputer_m = SimpleImputer(strategy="median")
        X_tr_m = imputer_m.fit_transform(X[tr_idx])
        X_va_m = imputer_m.transform(X[val_idx])
        multi_clf.fit(X_tr_m, y_multi[tr_idx])
        oof_multi[val_idx] = multi_clf.predict(X_va_m)

    pred_etio_labels = le.inverse_transform(oof_multi)
    per_class_f1 = {}
    for idx_cls, cls_name in enumerate(le.classes_):
        y_true_c = (y_multi == idx_cls).astype(int)
        y_pred_c = (oof_multi == idx_cls).astype(int)
        per_class_f1[cls_name] = {
            "support": int(y_true_c.sum()),
            "precision": float(precision_score(y_true_c, y_pred_c, zero_division=0)),
            "recall": float(recall_score(y_true_c, y_pred_c, zero_division=0)),
            "f1": float(f1_score(y_true_c, y_pred_c, zero_division=0)),
        }

    annotated = stay_df[["stay_id", "subject_id", "gt_is_respiratory", "gt_etiology_group"]].copy()
    annotated["pred_respiratory_prob"] = oof_bin_probs[best_bin_name]
    annotated["pred_is_respiratory"] = (oof_bin_probs[best_bin_name] >= 0.5).astype(int)
    annotated["pred_respiratory_etiology"] = pred_etio_labels

    stage1_summary = {
        "best_binary_model": best_bin_name,
        "binary_models": binary_results,
        "multiclass_etiology": {
            "oof_accuracy": float(accuracy_score(y_multi, oof_multi)),
            "balanced_accuracy": float(balanced_accuracy_score(y_multi, oof_multi)),
            "macro_f1": float(f1_score(y_multi, oof_multi, average="macro", zero_division=0)),
            "per_class": per_class_f1,
        },
    }
    return stage1_summary, annotated


def evaluate_stage2_deterioration(
    df: pd.DataFrame,
    phys_cols: List[str],
    n_splits: int = 5,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Evaluates acute respiratory failure / deterioration prediction (target_deterioration_lead)
    using strictly physiological features (no ICD flags, no instant_deterioration).
    Returns (metrics_by_model, oof_xgb_probabilities).
    """
    splitter = PatientGroupKFoldSplitter(n_splits=n_splits)
    splits = splitter.split(df, group_col="subject_id", n_splits=n_splits)

    X = df[phys_cols].fillna(0.0).values
    y = df["target_deterioration_lead"].values

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        ),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric="logloss"
        ),
    }

    metrics_out: Dict[str, Any] = {}
    oof_xgb = np.zeros(len(df), dtype=float)

    for name, model in models.items():
        accs, aurocs, auprcs, specs, senss, f1s, briers = [], [], [], [], [], [], []
        probs_oof = np.zeros(len(df), dtype=float)

        for tr_idx, val_idx in splits:
            clean, overlap_cnt, _ = validate_zero_patient_leakage(df.iloc[tr_idx], df.iloc[val_idx])
            assert clean and overlap_cnt == 0

            model.fit(X[tr_idx], y[tr_idx])
            probs = model.predict_proba(X[val_idx])[:, 1]
            preds = (probs >= 0.5).astype(int)
            probs_oof[val_idx] = probs

            tn, fp, fn, tp = confusion_matrix(y[val_idx], preds, labels=[0, 1]).ravel()
            accs.append(accuracy_score(y[val_idx], preds))
            if len(np.unique(y[val_idx])) > 1:
                aurocs.append(roc_auc_score(y[val_idx], probs))
                auprcs.append(average_precision_score(y[val_idx], probs))
            senss.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
            specs.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
            f1s.append(f1_score(y[val_idx], preds, zero_division=0))
            briers.append(brier_score_loss(y[val_idx], probs))

        if name == "XGBoost":
            oof_xgb = probs_oof

        metrics_out[name] = {
            "accuracy": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "auroc": float(np.mean(aurocs)) if aurocs else 0.5,
            "auprc": float(np.mean(auprcs)) if auprcs else 0.0,
            "sensitivity": float(np.mean(senss)),
            "specificity": float(np.mean(specs)),
            "f1": float(np.mean(f1s)),
            "brier": float(np.mean(briers)),
        }

    return metrics_out, oof_xgb


def _recommend_for_stay_row(
    row: pd.Series,
    predicted_risk: float,
    is_ards_or_copd: bool,
    controller: BoundedAdaptiveVentilatorController,
    case_label: str,
) -> Dict[str, Any]:
    """Computes bounded adaptive ventilator recommendation for one hourly patient row."""
    cur_fio2 = float(np.clip(row.get("fio2", 0.40) if pd.notna(row.get("fio2")) else 0.40, 0.21, 1.0))
    cur_peep = float(np.clip(row.get("peep", 8.0) if pd.notna(row.get("peep")) else 8.0, 5.0, 20.0))
    cur_vt = float(np.clip(row.get("tidal_volume", 420.0) if pd.notna(row.get("tidal_volume")) else 420.0, 250.0, 700.0))
    cur_rr = int(np.clip(row.get("respiratory_rate", 18.0) if pd.notna(row.get("respiratory_rate")) else 18, 10, 35))
    pbw = float(row.get("pbw_kg", 70.0) if pd.notna(row.get("pbw_kg")) else 70.0)
    plat = float(row.get("plateau_pressure", cur_peep + 12.0) if pd.notna(row.get("plateau_pressure")) else cur_peep + 12.0)
    dp = float(row.get("driving_pressure", max(8.0, plat - cur_peep)) if pd.notna(row.get("driving_pressure")) else max(8.0, plat - cur_peep))

    settings = VentilatorSettings(
        fio2=cur_fio2,
        peep=cur_peep,
        tidal_volume_ml=cur_vt,
        respiratory_rate=cur_rr,
        mode="VCV",
    )
    vitals = {
        "spo2": float(row.get("spo2", 95.0) if pd.notna(row.get("spo2")) else 95.0),
        "respiratory_rate": float(cur_rr),
        "plateau_pressure": plat,
        "driving_pressure": dp,
        "ph": float(row.get("ph", 7.38) if pd.notna(row.get("ph")) else 7.38),
        "paco2": float(row.get("paco2", 40.0) if pd.notna(row.get("paco2")) else 40.0),
    }
    rec = controller.evaluate_and_recommend(
        current_settings=settings,
        patient_vitals=vitals,
        pbw_kg=pbw,
        predicted_risk=float(predicted_risk),
        is_ards_or_copd=is_ards_or_copd,
    )
    return {
        "case": case_label,
        "stay_id": int(row["stay_id"]),
        "hour_from_intime": int(row["hour_from_intime"]),
        "predicted_risk": float(predicted_risk),
        "urgency_level": rec.urgency_level,
        "current_settings": rec.current_settings,
        "proposed_settings": rec.proposed_settings,
        "all_safety_passed": bool(rec.all_safety_passed),
        "requires_clinician_approval": bool(rec.requires_clinician_approval),
        "clinical_rationale": rec.clinical_rationale,
    }


def evaluate_stage3_ventilator_integration(
    df_resp: pd.DataFrame,
    predicted_risks: np.ndarray,
) -> List[Dict[str, Any]]:
    """
    Demonstrates closed-loop ARDSNet adaptive ventilator recommendations driven by
    physiological telemetry and predicted respiratory failure probabilities.
    """
    controller = BoundedAdaptiveVentilatorController()
    working = df_resp.copy()
    working["pred_risk"] = predicted_risks

    high_risk_row = working.sort_values("pred_risk", ascending=False).iloc[0]
    stable_row = (
        working[working["pred_risk"] < 0.25].iloc[0]
        if (working["pred_risk"] < 0.25).any()
        else working.sort_values("pred_risk").iloc[0]
    )

    return [
        _recommend_for_stay_row(
            high_risk_row,
            float(high_risk_row["pred_risk"]),
            True,
            controller,
            "High-Risk Respiratory Failure State",
        ),
        _recommend_for_stay_row(
            stable_row,
            float(stable_row["pred_risk"]),
            True,
            controller,
            "Stable Baseline State",
        ),
    ]


def format_markdown_report(summary: Dict[str, Any]) -> str:
    """Generates clean, zero-emoji Markdown summary report for Phase 1 working validation."""
    cs = summary["cohort_stats"]
    s1 = summary["stage1_disease_screening"]
    s2_full = summary["stage2_deterioration"]["full_cohort"]
    s2_resp = summary["stage2_deterioration"]["respiratory_cohort"]
    s3 = summary["stage3_ventilator_integration"]

    lines = [
        "# Phase 1 End-to-End Respiratory Screening, Failure Prediction & Ventilator Report",
        "",
        (
            "> **Feature Isolation Policy**: Strictly zero ICD diagnosis elaboration columns or target leaks "
            "(`has_*`, `primary_respiratory_etiology`, `instant_deterioration`) entered model feature matrices "
            f"(`{cs['physiological_feature_count']}` raw/derived physiological + ventilator parameters only)."
        ),
        "",
        "## 1. Stage 1: Stay-Level Respiratory Disease Screening (vs Held-Out MIMIC-IV ICD Labels)",
        "",
        "| Model | Fold Accuracy | Fold AUROC | Fold F1 |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for mname, vals in s1["binary_models"].items():
        lines.append(
            f"| {mname} | {vals['accuracy']*100:.2f}% | {vals['auroc']:.4f} | {vals['f1']:.4f} |"
        )

    mc = s1["multiclass_etiology"]
    lines.extend([
        "",
        f"- **Multi-Class Subtype Group OOF Accuracy**: `{mc['oof_accuracy']*100:.2f}%` (Balanced Accuracy: `{mc['balanced_accuracy']*100:.2f}%`)",
        f"- **Acute Resp Failure / ARDS Detection F1 (Pure Physiology)**: `{mc['per_class'].get('Acute Resp Failure / ARDS', {}).get('f1', 0.0):.4f}` "
        f"(Recall: `{mc['per_class'].get('Acute Resp Failure / ARDS', {}).get('recall', 0.0):.4f}`)",
        "",
        "## 2. Stage 2: Acute Respiratory Failure / Deterioration Prediction Accuracy",
        "",
        (
            f"### A. Respiratory-Oriented Cohort (`{cs['respiratory_rows']:,}` hourly rows, "
            f"`{cs['respiratory_stays']}` stays, `{cs['respiratory_patients']}` patients)"
        ),
        "",
        "| Model | Accuracy (+/- Std) | AUROC | AUPRC | Sensitivity | Specificity | F1 | Brier |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for mname, vals in s2_resp.items():
        lines.append(
            f"| {mname} | {vals['accuracy']*100:.2f}% (+/- {vals['accuracy_std']*100:.2f}%) | "
            f"{vals['auroc']:.4f} | {vals['auprc']:.4f} | {vals['sensitivity']:.4f} | "
            f"{vals['specificity']:.4f} | {vals['f1']:.4f} | {vals['brier']:.4f} |"
        )

    lines.extend([
        "",
        (
            f"### B. General ICU Cohort (`{cs['full_rows']:,}` hourly rows, "
            f"`{cs['full_stays']}` stays, `{cs['full_patients']}` patients)"
        ),
        "",
        "| Model | Accuracy (+/- Std) | AUROC | AUPRC | Sensitivity | Specificity | F1 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for mname, vals in s2_full.items():
        lines.append(
            f"| {mname} | {vals['accuracy']*100:.2f}% (+/- {vals['accuracy_std']*100:.2f}%) | "
            f"{vals['auroc']:.4f} | {vals['auprc']:.4f} | {vals['sensitivity']:.4f} | "
            f"{vals['specificity']:.4f} | {vals['f1']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Stage 3: Adaptive Ventilator Closed-Loop Control Integration",
        "",
        "| Scenario | Stay ID | Hour | Predicted Risk | Urgency | Current -> Proposed (FiO2 / PEEP / Vt) | All Safety Passed |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for item in s3:
        cur = item["current_settings"]
        prop = item["proposed_settings"]
        cur_str = f"{cur['fio2']:.2f} / {cur['peep']:.1f} / {cur['tidal_volume_ml']:.0f}mL"
        prop_str = f"{prop['fio2']:.2f} / {prop['peep']:.1f} / {prop['tidal_volume_ml']:.0f}mL"
        lines.append(
            f"| {item['case']} | {item['stay_id']} | {item['hour_from_intime']}h | "
            f"{item['predicted_risk']*100:.1f}% | `{item['urgency_level']}` | `{cur_str}` -> `{prop_str}` | "
            f"`{item['all_safety_passed']}` |"
        )

    lines.append("")
    return "\n".join(lines)


def execute_phase1_respiratory_pipeline(
    full_cohort_path: Path = DEFAULT_FULL_COHORT,
    resp_cohort_path: Path = DEFAULT_RESP_COHORT,
    pred_resp_csv_out: Optional[Path] = DEFAULT_PRED_RESP_OUT,
    json_out: Optional[Path] = DEFAULT_JSON_OUT,
    md_out: Optional[Path] = DEFAULT_MD_OUT,
) -> Dict[str, Any]:
    """Executes the complete Phase 1 screening, failure prediction, and ventilator control flow."""
    df_full = pd.read_csv(full_cohort_path)
    df_resp = pd.read_csv(resp_cohort_path)

    ok_full, rep_full = validate_cohort_dataframe(df_full, require_targets=True)
    ok_resp, rep_resp = validate_cohort_dataframe(df_resp, require_targets=True)
    if not ok_full or not ok_resp:
        raise ValueError(f"Schema check failed: full={rep_full.get('errors')}, resp={rep_resp.get('errors')}")

    # Attach held-out ICD labels strictly for Stage 1 evaluation comparison
    df_full_gt = attach_heldout_icd_ground_truth(df_full)
    phys_cols = extract_physiological_feature_columns(df_full_gt)

    # Stage 1: Stay-level physiological disease screening & etiology detection
    stay_df, stay_feat_cols = build_stay_level_physiological_matrix(df_full_gt, phys_cols)
    stage1_summary, stay_predictions = evaluate_stage1_disease_screening(stay_df, stay_feat_cols)

    # Merge stay-level physiological predictions back onto hourly records and export predicted respiratory CSV
    hourly_pred = df_full_gt.merge(
        stay_predictions[["stay_id", "pred_respiratory_prob", "pred_is_respiratory", "pred_respiratory_etiology"]],
        on="stay_id",
        how="left",
    )
    pred_resp_df = hourly_pred[hourly_pred["pred_is_respiratory"] == 1].copy()
    if pred_resp_csv_out is not None:
        pred_resp_csv_out.parent.mkdir(parents=True, exist_ok=True)
        pred_resp_df.to_csv(pred_resp_csv_out, index=False)

    # Stage 2: Hourly Acute Respiratory Failure / Deterioration Accuracy (Zero ICD Inputs)
    resp_phys_cols = extract_physiological_feature_columns(df_resp)
    stage2_full, _ = evaluate_stage2_deterioration(df_full, phys_cols)
    stage2_resp, oof_resp_xgb = evaluate_stage2_deterioration(df_resp, resp_phys_cols)

    # Stage 3: Adaptive Ventilator Closed-Loop Control Demo
    stage3_demos = evaluate_stage3_ventilator_integration(df_resp, oof_resp_xgb)

    summary: Dict[str, Any] = {
        "cohort_stats": {
            "full_rows": int(len(df_full)),
            "full_stays": int(df_full["stay_id"].nunique()),
            "full_patients": int(df_full["subject_id"].nunique()),
            "respiratory_rows": int(len(df_resp)),
            "respiratory_stays": int(df_resp["stay_id"].nunique()),
            "respiratory_patients": int(df_resp["subject_id"].nunique()),
            "predicted_respiratory_rows": int(len(pred_resp_df)),
            "predicted_respiratory_stays": int(pred_resp_df["stay_id"].nunique()),
            "physiological_feature_count": int(len(phys_cols)),
            "physiological_features": phys_cols,
        },
        "stage1_disease_screening": stage1_summary,
        "stage2_deterioration": {
            "full_cohort": stage2_full,
            "respiratory_cohort": stage2_resp,
        },
        "stage3_ventilator_integration": stage3_demos,
    }

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_text = format_markdown_report(summary)
        with open(md_out, "w", encoding="utf-8") as f:
            f.write(md_text)

    return summary


def _safe_stat(series: Optional[pd.Series], fn: str, default: Optional[float] = None) -> Optional[float]:
    """Computes a scalar summary statistic cleanly on non-null Series entries."""
    if series is None:
        return default
    clean = series.dropna()
    if clean.empty:
        return default
    return float(getattr(clean, fn)())


def analyze_physiological_signature(stay_hourly_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Elaborates observed physiological dysfunction purely from ICU telemetry, ABGs,
    and ventilator mechanics (strictly zero ICD inputs).
    """
    summary = {
        "stay_hours": int(len(stay_hourly_df)),
        "min_spo2": _safe_stat(stay_hourly_df.get("spo2"), "min"),
        "mean_spo2": _safe_stat(stay_hourly_df.get("spo2"), "mean"),
        "min_pf_ratio": _safe_stat(stay_hourly_df.get("pf_ratio"), "min"),
        "mean_pf_ratio": _safe_stat(stay_hourly_df.get("pf_ratio"), "mean"),
        "min_sf_ratio": _safe_stat(stay_hourly_df.get("sf_ratio"), "min"),
        "max_paco2": _safe_stat(stay_hourly_df.get("paco2"), "max"),
        "min_ph": _safe_stat(stay_hourly_df.get("ph"), "min"),
        "max_respiratory_rate": _safe_stat(stay_hourly_df.get("respiratory_rate"), "max"),
        "mean_respiratory_rate": _safe_stat(stay_hourly_df.get("respiratory_rate"), "mean"),
        "max_fio2": _safe_stat(stay_hourly_df.get("fio2"), "max"),
        "max_peep": _safe_stat(stay_hourly_df.get("peep"), "max"),
        "max_driving_pressure": _safe_stat(stay_hourly_df.get("driving_pressure"), "max"),
        "max_plateau_pressure": _safe_stat(stay_hourly_df.get("plateau_pressure"), "max"),
        "max_lactate": _safe_stat(stay_hourly_df.get("lactate"), "max"),
        "pct_hypoxemic_pf300": float((stay_hourly_df["pf_ratio"] <= 300).mean()) if "pf_ratio" in stay_hourly_df else 0.0,
        "pct_hypercapnia": float((stay_hourly_df["paco2"] > 45).mean()) if "paco2" in stay_hourly_df else 0.0,
        "pct_vent_active": float(stay_hourly_df["tidal_volume"].notna().mean()) if "tidal_volume" in stay_hourly_df else 0.0,
    }

    drivers: List[str] = []
    min_pf = summary["min_pf_ratio"]
    min_spo2 = summary["min_spo2"]
    max_paco2 = summary["max_paco2"]
    min_ph = summary["min_ph"]
    max_dp = summary["max_driving_pressure"]
    max_rr = summary["max_respiratory_rate"]
    max_fio2 = summary["max_fio2"]
    pct_vent = summary["pct_vent_active"]

    hypoxemic = (min_pf is not None and min_pf <= 300) or (min_spo2 is not None and min_spo2 < 92)
    severe_hypoxemic = (min_pf is not None and min_pf <= 200) or (min_spo2 is not None and min_spo2 < 88)
    hypercapnic = max_paco2 is not None and max_paco2 > 45
    acidotic = min_ph is not None and min_ph < 7.35

    if severe_hypoxemic:
        parts = []
        if min_pf is not None:
            parts.append(f"min P/F={min_pf:.1f} mmHg")
        if min_spo2 is not None:
            parts.append(f"min SpO2={min_spo2:.1f}%")
        detail = f" ({', '.join(parts)})" if parts else ""
        drivers.append(f"Severe oxygenation deficit observed{detail}.")
    elif hypoxemic:
        parts = []
        if min_pf is not None:
            parts.append(f"min P/F={min_pf:.1f} mmHg <= 300")
        if min_spo2 is not None:
            parts.append(f"min SpO2={min_spo2:.1f}%")
        detail = f" ({', '.join(parts)})" if parts else ""
        drivers.append(f"Mild-to-moderate oxygenation impairment{detail}.")

    if hypercapnic:
        acid_note = f" with acidosis (min pH={min_ph:.2f} < 7.35)" if acidotic and min_ph is not None else ""
        drivers.append(
            f"Hypercapnic CO2 retention (max PaCO2={max_paco2:.1f} mmHg > 45{acid_note}), characteristic of alveolar hypoventilation or obstructive airway disease (COPD/Asthma exacerbation)."
        )
    elif acidotic and min_ph is not None:
        drivers.append(f"Acidemia observed (min pH={min_ph:.2f} < 7.35).")

    if max_dp is not None and max_dp > 14:
        drivers.append(
            f"Elevated lung parenchymal strain (max Driving Pressure={max_dp:.1f} cmH2O > 14; invasive support {pct_vent*100:.0f}% of ICU stay)."
        )
    elif pct_vent >= 0.25 or (max_fio2 is not None and max_fio2 >= 0.50):
        fio2_txt = f", max FiO2={max_fio2:.2f}" if max_fio2 is not None else ""
        drivers.append(
            f"Sustained respiratory support required (mechanical ventilation active {pct_vent*100:.0f}% of hours{fio2_txt})."
        )

    if max_rr is not None and max_rr >= 24:
        drivers.append(f"Tachypnea / elevated work of breathing (max RR={max_rr:.0f} breaths/min >= 24).")

    if summary["max_lactate"] is not None and summary["max_lactate"] > 2.0:
        drivers.append(f"Elevated systemic lactate (max={summary['max_lactate']:.2f} mmol/L > 2.0), indicating potential tissue hypoxia or sepsis load.")

    if not drivers:
        drivers.append("Vital signs, oxygenation ratios, and ventilatory mechanics remained within baseline stability limits.")

    if severe_hypoxemic and hypercapnic:
        mechanism = "Mixed Hypoxemic & Hypercapnic Respiratory Failure Signature"
    elif severe_hypoxemic:
        mechanism = "Severe Hypoxemic Gas-Exchange Failure / ARDS-Range Signature"
    elif hypercapnic:
        mechanism = "Hypercapnic / Obstructive Airway Decompensation Signature (COPD / Asthma Profile)"
    elif hypoxemic or pct_vent >= 0.25 or (max_rr is not None and max_rr >= 24):
        mechanism = "Moderate Parenchymal / Tachypneic Respiratory Distress Signature"
    else:
        mechanism = "Stable / Compensated Baseline Respiratory Mechanics"

    return {
        "physiological_signature": mechanism,
        "clinical_drivers": drivers,
        "vitals_summary": {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in summary.items()
        },
    }


def load_patient_icd_ground_truth(
    subject_id: int,
    hadm_ids: List[int],
    extractor: Optional[MimicIvExtractor] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Loads all held-out MIMIC-IV diagnoses_icd records per admission for comparison
    against physiological model predictions (strictly excluded from model features).
    """
    ext = extractor or MimicIvExtractor()
    diag = pd.read_csv(ext._csv_path(ext.hosp_dir, "diagnoses_icd"))
    d_diag = pd.read_csv(ext._csv_path(ext.hosp_dir, "d_icd_diagnoses"))

    pt_diag = diag[diag["subject_id"] == subject_id].merge(d_diag, on=["icd_code", "icd_version"], how="left")
    matched = extract_detailed_respiratory_diagnoses(
        diag[diag["subject_id"] == subject_id],
        d_diag,
        include_thoracic_malignancy=True,
    )

    out: Dict[int, Dict[str, Any]] = {}
    for hid in hadm_ids:
        hid_matched = matched[matched["hadm_id"] == hid].drop_duplicates(subset=["icd_code", "icd_version"])
        hid_all = pt_diag[pt_diag["hadm_id"] == hid].drop_duplicates(subset=["icd_code", "icd_version"])

        resp_records = [
            {
                "icd_code": str(r["icd_code"]),
                "icd_version": int(r["icd_version"]),
                "long_title": str(r["long_title"]),
                "category": str(r["respiratory_category"]),
            }
            for _, r in hid_matched.iterrows()
        ]
        all_titles_lower = hid_all["long_title"].fillna("").astype(str).str.lower()
        has_thoracic_malignancy = any(
            r["category"] == "Thoracic / Lung Malignancy (Unstaged in ICD)" for r in resp_records
        )
        history_notes = hid_all[
            all_titles_lower.str.contains("malignant neoplasm", na=False)
            & all_titles_lower.str.contains("lung|bronchus", na=False)
            & all_titles_lower.str.contains("personal history|family history", na=False)
        ]["long_title"].tolist()

        if len(hid_matched) > 0:
            primary_cat = next(
                (p for p in DETAILED_ETIOLOGY_PRIORITY if p in hid_matched["respiratory_category"].values),
                hid_matched["respiratory_category"].iloc[0],
            )
            primary_group = consolidate_etiology_group(primary_cat)
            gt_is_resp = True
        else:
            primary_cat = "Non-Respiratory"
            primary_group = "Non-Respiratory"
            gt_is_resp = False

        staging_note = (
            "Active thoracic/lung malignancy ICD recorded, but MIMIC-IV tabular ICD diagnoses do not contain TNM Stage 2/Stage 3 clinical staging (notes/pathology required)."
            if has_thoracic_malignancy
            else "No cancer staging exists in MIMIC-IV Demo respiratory ICD tables (note: 'stage' ICD titles in MIMIC-IV Demo only denote Chronic Kidney Disease or Pressure Ulcers)."
        )

        out[int(hid)] = {
            "gt_is_respiratory": gt_is_resp,
            "gt_primary_category": primary_cat,
            "gt_etiology_group": primary_group,
            "respiratory_and_thoracic_icds": resp_records,
            "thoracic_history_icds": history_notes,
            "has_unstaged_thoracic_malignancy": has_thoracic_malignancy,
            "staging_availability_note": staging_note,
            "total_icd_codes_recorded": int(len(hid_all)),
        }
    return out


def diagnose_patient_by_id(
    subject_id: int,
    stay_id: Optional[int] = None,
    full_cohort_path: Path = DEFAULT_FULL_COHORT,
    extractor: Optional[MimicIvExtractor] = None,
) -> Dict[str, Any]:
    """
    Runs strict zero-patient-leakage inference for a single patient (`subject_id`):
      1. Pure-physiology respiratory disease screening (YES/NO + probability + clinical drivers)
      2. Phenotype/etiology probability breakdown + physiological elaboration
      3. Comparison against held-out MIMIC-IV ICD ground truth
      4. Hourly acute respiratory failure risk + ARDSNet bounded ventilator guidance
    """
    df_full = pd.read_csv(full_cohort_path)
    ok_full, rep_full = validate_cohort_dataframe(df_full, require_targets=True)
    if not ok_full:
        raise ValueError(f"Cohort schema validation failed: {rep_full.get('errors')}")

    available_subjects = sorted(df_full["subject_id"].unique().tolist())
    if int(subject_id) not in available_subjects:
        sample = ", ".join(str(s) for s in available_subjects[:10])
        raise ValueError(
            f"Patient subject_id={subject_id} not found in cohort ({len(available_subjects)} patients). "
            f"Example valid IDs: {sample}"
        )

    df_full_gt = attach_heldout_icd_ground_truth(df_full, extractor=extractor)
    phys_cols = extract_physiological_feature_columns(df_full_gt)
    stay_df, stay_feat_cols = build_stay_level_physiological_matrix(df_full_gt, phys_cols)

    target_stays = stay_df[stay_df["subject_id"] == int(subject_id)].copy()
    if stay_id is not None:
        target_stays = target_stays[target_stays["stay_id"] == int(stay_id)].copy()
        if target_stays.empty:
            valid_stays = stay_df[stay_df["subject_id"] == int(subject_id)]["stay_id"].tolist()
            raise ValueError(f"stay_id={stay_id} not found for subject_id={subject_id} (available: {valid_stays})")

    train_stays = stay_df[stay_df["subject_id"] != int(subject_id)].copy()
    clean_stay, overlap_stay, _ = validate_zero_patient_leakage(train_stays, target_stays)
    assert clean_stay and overlap_stay == 0

    train_hourly = df_full_gt[df_full_gt["subject_id"] != int(subject_id)].copy()
    target_hourly = df_full_gt[df_full_gt["subject_id"] == int(subject_id)].copy()
    clean_hr, overlap_hr, _ = validate_zero_patient_leakage(train_hourly, target_hourly)
    assert clean_hr and overlap_hr == 0

    # Train Stage 1A binary respiratory screening strictly on held-out patients
    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(train_stays[stay_feat_cols].values)
    X_te = imp.transform(target_stays[stay_feat_cols].values)
    y_tr_bin = train_stays["gt_is_respiratory"].values

    lr_bin = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1, random_state=42))
    rf_bin = RandomForestClassifier(n_estimators=200, max_depth=6, n_jobs=-1, random_state=42)
    lr_bin.fit(X_tr, y_tr_bin)
    rf_bin.fit(X_tr, y_tr_bin)
    probs_lr = lr_bin.predict_proba(X_te)[:, 1]
    probs_rf = rf_bin.predict_proba(X_te)[:, 1]
    probs_ens = 0.5 * probs_lr + 0.5 * probs_rf

    # Train Stage 1B multi-class phenotype breakdown strictly on held-out patients
    le = LabelEncoder()
    y_tr_multi = le.fit_transform(train_stays["gt_etiology_group"].values)
    rf_multi = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )
    rf_multi.fit(X_tr, y_tr_multi)
    probs_multi = rf_multi.predict_proba(X_te)

    # Train Stage 2 hourly deterioration risk predictor strictly on held-out patients
    X_hr_tr = train_hourly[phys_cols].fillna(0.0).values
    y_hr_tr = train_hourly["target_deterioration_lead"].values
    rf_stage2 = RandomForestClassifier(n_estimators=100, max_depth=6, n_jobs=-1, random_state=42)
    rf_stage2.fit(X_hr_tr, y_hr_tr)

    hadm_ids = [int(h) for h in target_hourly["hadm_id"].unique().tolist()]
    gt_icds = load_patient_icd_ground_truth(int(subject_id), hadm_ids, extractor=extractor)
    controller = BoundedAdaptiveVentilatorController()

    stay_reports: List[Dict[str, Any]] = []
    for idx_pos, (_, srow) in enumerate(target_stays.iterrows()):
        cur_stay_id = int(srow["stay_id"])
        stay_hr = target_hourly[target_hourly["stay_id"] == cur_stay_id].sort_values("hour_from_intime").copy()
        cur_hadm_id = int(stay_hr["hadm_id"].iloc[0])

        hr_probs = rf_stage2.predict_proba(stay_hr[phys_cols].fillna(0.0).values)[:, 1]
        stay_hr["pred_failure_risk"] = hr_probs

        lr_p = float(probs_lr[idx_pos])
        rf_p = float(probs_rf[idx_pos])
        ens_p = float(probs_ens[idx_pos])
        screen_pos = ens_p >= 0.5

        cls_probs = {
            str(cls_name): round(float(probs_multi[idx_pos][cls_i]), 4)
            for cls_i, cls_name in enumerate(le.classes_)
        }
        sorted_cls = dict(sorted(cls_probs.items(), key=lambda kv: kv[1], reverse=True))
        top_etiology = next(iter(sorted_cls))

        resp_only = {k: v for k, v in sorted_cls.items() if k != "Non-Respiratory"}
        resp_sum = sum(resp_only.values())
        resp_conditional = {
            k: round(v / resp_sum, 4) if resp_sum > 0 else round(1.0 / max(len(resp_only), 1), 4)
            for k, v in resp_only.items()
        }
        top_resp_etiology = next(iter(resp_conditional)) if resp_conditional else "Unknown"

        phys_sig = analyze_physiological_signature(stay_hr)
        gt_info = gt_icds.get(cur_hadm_id, {})
        gt_resp = bool(gt_info.get("gt_is_respiratory", False))
        if screen_pos and gt_resp:
            screen_verdict = "MATCH (True Positive)"
        elif (not screen_pos) and (not gt_resp):
            screen_verdict = "MATCH (True Negative)"
        elif screen_pos and (not gt_resp):
            screen_verdict = "MISMATCH (False Positive)"
        else:
            screen_verdict = "MISMATCH (False Negative)"

        peak_row = stay_hr.sort_values("pred_failure_risk", ascending=False).iloc[0]
        latest_row = stay_hr.iloc[-1]
        is_obstr_or_arf = gt_info.get("gt_etiology_group") in (
            "Acute Resp Failure / ARDS",
            "COPD / Obstructive Airway",
        )
        vent_recs = [
            _recommend_for_stay_row(
                peak_row,
                float(peak_row["pred_failure_risk"]),
                is_obstr_or_arf or screen_pos,
                controller,
                "Peak Failure Risk Hour",
            ),
            _recommend_for_stay_row(
                latest_row,
                float(latest_row["pred_failure_risk"]),
                is_obstr_or_arf or screen_pos,
                controller,
                "Latest ICU Hour",
            ),
        ]

        stay_reports.append({
            "stay_id": cur_stay_id,
            "hadm_id": cur_hadm_id,
            "age": int(stay_hr["age"].iloc[0]),
            "gender": str(stay_hr["gender"].iloc[0]),
            "pbw_kg": round(float(stay_hr["pbw_kg"].iloc[0]), 2),
            "total_icu_hours": int(len(stay_hr)),
            "stage1_respiratory_screening": {
                "respiratory_issue_detected": bool(screen_pos),
                "ensemble_probability": round(ens_p, 4),
                "logistic_regression_probability": round(lr_p, 4),
                "random_forest_probability": round(rf_p, 4),
                "verdict_vs_mimic_icd": screen_verdict,
            },
            "stage1_disease_breakdown": {
                "predicted_top_etiology_group": top_etiology,
                "predicted_respiratory_subtype": top_resp_etiology,
                "conditional_respiratory_probabilities": resp_conditional,
                "ml_phenotype_probabilities": sorted_cls,
                "physiological_signature": phys_sig["physiological_signature"],
                "clinical_drivers": phys_sig["clinical_drivers"],
                "vitals_summary": phys_sig["vitals_summary"],
            },
            "mimic_ground_truth_comparison": {
                "gt_is_respiratory": gt_resp,
                "gt_primary_category": gt_info.get("gt_primary_category", "Non-Respiratory"),
                "gt_etiology_group": gt_info.get("gt_etiology_group", "Non-Respiratory"),
                "etiology_group_match": bool(top_etiology == gt_info.get("gt_etiology_group")),
                "respiratory_and_thoracic_icds": gt_info.get("respiratory_and_thoracic_icds", []),
                "thoracic_history_icds": gt_info.get("thoracic_history_icds", []),
                "has_unstaged_thoracic_malignancy": bool(gt_info.get("has_unstaged_thoracic_malignancy", False)),
                "staging_availability_note": gt_info.get("staging_availability_note", ""),
                "total_icd_codes_recorded": int(gt_info.get("total_icd_codes_recorded", 0)),
            },
            "stage2_failure_risk": {
                "peak_deterioration_risk": round(float(stay_hr["pred_failure_risk"].max()), 4),
                "peak_risk_hour": int(peak_row["hour_from_intime"]),
                "mean_deterioration_risk": round(float(stay_hr["pred_failure_risk"].mean()), 4),
                "observed_gt_deterioration_hours": int(stay_hr["target_deterioration_lead"].sum()),
            },
            "stage3_ventilator_recommendations": vent_recs,
        })

    return {
        "subject_id": int(subject_id),
        "stays_evaluated": int(len(stay_reports)),
        "feature_isolation": {
            "physiological_feature_count": int(len(phys_cols)),
            "zero_patient_leakage": True,
            "zero_icd_input_leakage": True,
        },
        "stays": stay_reports,
    }


def format_patient_diagnosis_report(report: Dict[str, Any]) -> str:
    """Renders structured zero-emoji CLI diagnosis and breakdown summary for one patient."""
    lines = [
        "=" * 84,
        f"PATIENT-LEVEL RESPIRATORY SCREENING & DISEASE BREAKDOWN (subject_id={report['subject_id']})",
        "=" * 84,
        (
            f"[*] Feature Policy: Strictly {report['feature_isolation']['physiological_feature_count']} physiological & "
            "ventilator parameters (Zero ICD input leakage; target patient held out of training)."
        ),
    ]
    for st in report["stays"]:
        s1 = st["stage1_respiratory_screening"]
        bd = st["stage1_disease_breakdown"]
        gt = st["mimic_ground_truth_comparison"]
        s2 = st["stage2_failure_risk"]
        lines.extend([
            "-" * 84,
            f"ICU Stay #{st['stay_id']} (hadm_id={st['hadm_id']}) | Age={st['age']} | Sex={st['gender']} | PBW={st['pbw_kg']} kg | Hours={st['total_icu_hours']}",
            f"  [STEP 1] Respiratory Issue Detected (Pure Physiology): {'YES' if s1['respiratory_issue_detected'] else 'NO'} "
            f"(Prob={s1['ensemble_probability']*100:.1f}% | LR={s1['logistic_regression_probability']*100:.1f}%, RF={s1['random_forest_probability']*100:.1f}%)",
            f"           Verification vs MIMIC-IV ICDs          : {s1['verdict_vs_mimic_icd']}",
            f"  [STEP 2] Disease Breakdown & Clinical Elaboration :",
            f"           Physiological Mechanism Signature      : {bd['physiological_signature']}",
            f"           Top ML Phenotype Prediction            : {bd['predicted_top_etiology_group']} "
            + "(" + ", ".join(f"{k}: {v*100:.1f}%" for k, v in list(bd["ml_phenotype_probabilities"].items())[:4]) + ")",
            f"           Top Specific Respiratory Subtype       : {bd['predicted_respiratory_subtype']} "
            + "(" + ", ".join(f"{k}: {v*100:.1f}%" for k, v in bd["conditional_respiratory_probabilities"].items()) + ")",
            "           Clinical Telemetry Drivers             :",
        ])
        for drv in bd["clinical_drivers"]:
            lines.append(f"             * {drv}")
        lines.extend([
            f"           Held-Out MIMIC-IV Primary ICD Category : {gt['gt_primary_category']} (Group={gt['gt_etiology_group']}, GroupMatch={gt['etiology_group_match']})",
            "           Recorded MIMIC-IV Respiratory / Thoracic ICDs:",
        ])
        if gt["respiratory_and_thoracic_icds"]:
            for rec in gt["respiratory_and_thoracic_icds"]:
                lines.append(f"             - [{rec['icd_code']}] {rec['long_title']} -> {rec['category']}")
        else:
            lines.append("             - None recorded (Non-respiratory ICU admission)")
        if gt["thoracic_history_icds"]:
            for hnote in gt["thoracic_history_icds"]:
                lines.append(f"             - [History Only] {hnote}")
        lines.append(f"           Staging Note                           : {gt['staging_availability_note']}")
        lines.extend([
            f"  [STEP 3] 4-6h Failure Risk & Ventilator Control   :",
            f"           Peak Risk={s2['peak_deterioration_risk']*100:.1f}% at hour {s2['peak_risk_hour']}h "
            f"(Observed GT positive hours: {s2['observed_gt_deterioration_hours']})",
        ])
        for v in st["stage3_ventilator_recommendations"]:
            cur = v["current_settings"]
            prop = v["proposed_settings"]
            lines.append(
                f"             * {v['case']} (@ {v['hour_from_intime']}h, Urgency={v['urgency_level']}, Safety={v['all_safety_passed']}): "
                f"FiO2 {cur['fio2']:.2f}->{prop['fio2']:.2f}, PEEP {cur['peep']:.1f}->{prop['peep']:.1f}, "
                f"Vt {cur['tidal_volume_ml']:.0f}->{prop['tidal_volume_ml']:.0f} mL"
            )
    lines.append("=" * 84)
    return "\n".join(lines)


def build_cli_parser() -> argparse.ArgumentParser:
    """Creates CLI argument parser for batch evaluation and single-patient diagnosis."""
    parser = argparse.ArgumentParser(
        description="Phase 1 Respiratory Screening, Failure Prediction & Adaptive Ventilator Pipeline"
    )
    parser.add_argument(
        "--patient-id",
        "--subject-id",
        dest="patient_id",
        type=int,
        default=None,
        help="Target patient subject_id for Step 1 screening, disease breakdown, ICD comparison, and ventilator guidance.",
    )
    parser.add_argument(
        "--stay-id",
        type=int,
        default=None,
        help="Optional ICU stay_id filter when using --patient-id.",
    )
    parser.add_argument(
        "--cohort-path",
        type=Path,
        default=DEFAULT_FULL_COHORT,
        help="Path to processed cohort CSV.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON output when running --patient-id.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.patient_id is not None:
        try:
            report = diagnose_patient_by_id(
                subject_id=args.patient_id,
                stay_id=args.stay_id,
                full_cohort_path=args.cohort_path,
            )
        except ValueError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_patient_diagnosis_report(report))
        return 0

    summary = execute_phase1_respiratory_pipeline(full_cohort_path=args.cohort_path)
    cs = summary["cohort_stats"]
    s1 = summary["stage1_disease_screening"]
    s2_resp = summary["stage2_deterioration"]["respiratory_cohort"]
    s3 = summary["stage3_ventilator_integration"]

    print("=" * 84)
    print("PHASE 1 COMPLETE WORKING SYSTEM: RESPIRATORY DETECTION, FAILURE & CONTROL")
    print("=" * 84)
    print(f"[*] Features Used : {cs['physiological_feature_count']} physiological & ventilator parameters (ZERO ICD leakage)")
    print(f"[*] Full Cohort   : {cs['full_rows']:,} hrs | {cs['full_stays']} stays | {cs['full_patients']} patients")
    print(f"[*] Pred Resp CSV : {cs['predicted_respiratory_rows']:,} hrs | {cs['predicted_respiratory_stays']} predicted stays")
    print(f"[*] GT Resp CSV   : {cs['respiratory_rows']:,} hrs | {cs['respiratory_stays']} ICD-confirmed stays | {cs['respiratory_patients']} patients")
    print("-" * 84)
    print("STAGE 1: Stay-Level Respiratory Disease Screening (vs Held-Out MIMIC-IV ICDs)")
    for mname, vals in s1["binary_models"].items():
        print(f"  - {mname:20s}: Acc={vals['accuracy']*100:5.2f}% | AUROC={vals['auroc']:.4f} | F1={vals['f1']:.4f}")
    arf_stats = s1["multiclass_etiology"]["per_class"].get("Acute Resp Failure / ARDS", {})
    print(
        f"  - Multi-Class Phenotype Acc={s1['multiclass_etiology']['oof_accuracy']*100:5.2f}% | "
        f"Acute Resp Failure / ARDS Recall={arf_stats.get('recall', 0)*100:.1f}%, F1={arf_stats.get('f1', 0):.4f}"
    )
    print("-" * 84)
    print("STAGE 2: Hourly Acute Respiratory Failure Prediction (Respiratory Cohort, Pure Physiology)")
    for mname, vals in s2_resp.items():
        print(
            f"  - {mname:20s}: Acc={vals['accuracy']*100:5.2f}% | AUROC={vals['auroc']:.4f} | "
            f"AUPRC={vals['auprc']:.4f} | Spec={vals['specificity']*100:5.2f}% | F1={vals['f1']:.4f}"
        )
    print("-" * 84)
    print("STAGE 3: Closed-Loop Adaptive Ventilator Recommendations (ARDSNet Bounded)")
    for item in s3:
        cur = item["current_settings"]
        prop = item["proposed_settings"]
        print(
            f"  - {item['case']} (Stay #{item['stay_id']} @ {item['hour_from_intime']}h, Risk={item['predicted_risk']*100:.1f}%): "
            f"FiO2 {cur['fio2']:.2f}->{prop['fio2']:.2f}, PEEP {cur['peep']:.1f}->{prop['peep']:.1f}, "
            f"Vt {cur['tidal_volume_ml']:.0f}->{prop['tidal_volume_ml']:.0f} mL | Safety={item['all_safety_passed']}"
        )
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
