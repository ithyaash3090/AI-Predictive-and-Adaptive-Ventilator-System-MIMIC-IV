"""
Publication-Grade Cohort Summary Table Generator (Table 1 Style).
Stratifies ICU clinical time-series across Overall Cohort, Deterioration Event Stays,
and Stable Stays, computing sample sizes, demographics, baseline clinical physiology
and ventilator mechanics, and comorbidity prevalence in GitHub-Flavored Markdown.

Assigned for Week 2 Task 2.9 (Issue #56) - Assigned to @bhashinimanju640-star.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_COHORT_PATH = Path("outputs") / "processed_mimic_cohort.csv"
FALLBACK_COHORT_PATH = Path("outputs") / "respiratory_cohort.csv"
DEFAULT_OUTPUT_MD = Path("outputs") / "cohort_summary_table.md"

PHYSIOLOGY_SPECS: List[Tuple[str, str, int]] = [
    ("heart_rate", "Heart Rate (bpm)", 1),
    ("respiratory_rate", "Respiratory Rate (insp/min)", 1),
    ("spo2", "SpO2 (%)", 1),
    ("mean_arterial_pressure", "MAP (mmHg)", 1),
    ("fio2", "FiO2 (fraction)", 2),
    ("peep", "PEEP (cmH2O)", 1),
    ("driving_pressure", "Driving Pressure (cmH2O)", 1),
    ("sf_ratio", "SpO2/FiO2 Ratio", 1),
    ("rox_index", "ROX Index", 2),
]

COMORBIDITY_SPECS: List[Tuple[str, str]] = [
    ("has_respiratory_failure", "Acute Respiratory Failure"),
    ("has_ards", "ARDS"),
    ("has_pneumonia", "Pneumonia"),
    ("has_copd", "COPD"),
    ("has_sepsis", "Sepsis"),
]


def resolve_cohort_path(custom_path: Optional[str] = None) -> Path:
    """Resolves input cohort CSV path with fallback priority."""
    if custom_path:
        p = Path(custom_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified cohort file not found: {custom_path}")

    if DEFAULT_COHORT_PATH.is_file():
        return DEFAULT_COHORT_PATH
    if FALLBACK_COHORT_PATH.is_file():
        return FALLBACK_COHORT_PATH

    raise FileNotFoundError(
        f"Neither default cohort ({DEFAULT_COHORT_PATH}) nor fallback cohort "
        f"({FALLBACK_COHORT_PATH}) was found."
    )


def format_median_iqr(series: pd.Series, decimals: int = 1) -> str:
    """Formats a numeric series as 'median [Q25 - Q75]'."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return "N/A"
    med = float(clean.median())
    q25 = float(clean.quantile(0.25))
    q75 = float(clean.quantile(0.75))
    return f"{med:.{decimals}f} [{q25:.{decimals}f} - {q75:.{decimals}f}]"


def format_mean_sd(series: pd.Series, decimals: int = 1) -> str:
    """Formats a numeric series as 'mean +/- SD'."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return "N/A"
    mean_val = float(clean.mean())
    std_val = float(clean.std(ddof=1)) if len(clean) > 1 else 0.0
    return f"{mean_val:.{decimals}f} +/- {std_val:.{decimals}f}"


def stratify_cohort(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits cohort DataFrame into:
    - Overall Cohort (all rows)
    - Deterioration Event Stays (stays with >=1 deterioration event)
    - Stable Stays (stays with 0 deterioration events)
    """
    if "stay_id" not in df.columns:
        raise ValueError("Cohort DataFrame must contain 'stay_id' column.")

    if "instant_deterioration" in df.columns:
        event_col = "instant_deterioration"
    elif "target_deterioration_lead" in df.columns:
        event_col = "target_deterioration_lead"
    else:
        raise ValueError(
            "Cohort DataFrame must contain 'instant_deterioration' or "
            "'target_deterioration_lead' for stratification."
        )

    stay_flags = df.groupby("stay_id")[event_col].max()
    det_stays = set(stay_flags[stay_flags == 1].index)
    stable_stays = set(stay_flags[stay_flags != 1].index)

    df_det = df[df["stay_id"].isin(det_stays)].copy()
    df_stable = df[df["stay_id"].isin(stable_stays)].copy()
    return df.copy(), df_det, df_stable


def compute_stratum_metrics(df_stratum: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes publication-ready Table 1 metrics for a single cohort stratum.
    Demographics and comorbidities are aggregated at the stay level; clinical
    physiology and ventilator mechanics are summarized across hourly records.
    """
    n_patients = int(df_stratum["subject_id"].nunique()) if "subject_id" in df_stratum.columns else 0
    n_stays = int(df_stratum["stay_id"].nunique()) if "stay_id" in df_stratum.columns else 0
    n_records = int(len(df_stratum))

    # Stay-level deduplicated view for demographics & comorbidities
    stay_df = df_stratum.drop_duplicates(subset=["stay_id"]) if n_stays > 0 else df_stratum

    # Demographics
    age_str = format_median_iqr(stay_df["age"], decimals=1) if "age" in stay_df.columns else "N/A"
    pbw_str = format_mean_sd(stay_df["pbw_kg"], decimals=1) if "pbw_kg" in stay_df.columns else "N/A"

    if "gender" in stay_df.columns and not stay_df["gender"].dropna().empty:
        g = stay_df["gender"].astype(str).str.upper().str.strip()
        n_g = len(g)
        pct_f = 100.0 * float((g == "F").sum()) / n_g
        pct_m = 100.0 * float((g == "M").sum()) / n_g
        gender_str = f"{pct_f:.1f}% F / {pct_m:.1f}% M"
    else:
        gender_str = "N/A"

    # Physiology & Mechanics (median [IQR])
    physiology: Dict[str, str] = {}
    for col, label, dec in PHYSIOLOGY_SPECS:
        if col in df_stratum.columns:
            physiology[label] = format_median_iqr(df_stratum[col], decimals=dec)
        else:
            physiology[label] = "N/A"

    # Comorbidities (% of stays)
    comorbidities: Dict[str, str] = {}
    for col, label in COMORBIDITY_SPECS:
        if col in stay_df.columns and len(stay_df) > 0:
            vals = pd.to_numeric(stay_df[col], errors="coerce").fillna(0.0)
            cnt = int((vals > 0).sum())
            pct = 100.0 * cnt / len(stay_df)
            comorbidities[label] = f"{pct:.1f}% ({cnt})"
        else:
            comorbidities[label] = "N/A"

    return {
        "n_patients": n_patients,
        "n_stays": n_stays,
        "n_records": n_records,
        "age": age_str,
        "gender": gender_str,
        "pbw": pbw_str,
        "physiology": physiology,
        "comorbidities": comorbidities,
    }


def build_markdown_table(
    overall: Dict[str, Any],
    deterioration: Dict[str, Any],
    stable: Dict[str, Any],
    source_path: Path,
) -> str:
    """
    Formats stratified cohort metrics into a clean GitHub-Flavored Markdown
    Table 1 (strictly zero emojis).
    """
    lines: List[str] = [
        "# MIMIC-IV Cohort Summary Table (Table 1)",
        "",
        f"**Source Dataset**: `{source_path}`  ",
        "**Stratification**: Overall Cohort vs Deterioration Event Stays vs Stable Stays (No Deterioration Event)  ",
        "**Summary Convention**: Continuous physiology reported as `Median [IQR]`; Predicted Body Weight as `Mean +/- SD`",
        "",
        "| Characteristic | Overall Cohort | Deterioration Event Stays | Stable Stays |",
        "| :--- | :--- | :--- | :--- |",
        f"| **Sample Size** | | | |",
        f"| Unique Patients (n) | {overall['n_patients']:,} | {deterioration['n_patients']:,} | {stable['n_patients']:,} |",
        f"| Total ICU Stays (n) | {overall['n_stays']:,} | {deterioration['n_stays']:,} | {stable['n_stays']:,} |",
        f"| Hourly Monitoring Records (n) | {overall['n_records']:,} | {deterioration['n_records']:,} | {stable['n_records']:,} |",
        f"| **Demographics** | | | |",
        f"| Age, years (Median [IQR]) | {overall['age']} | {deterioration['age']} | {stable['age']} |",
        f"| Gender (% Female / % Male) | {overall['gender']} | {deterioration['gender']} | {stable['gender']} |",
        f"| Predicted Body Weight, kg (Mean +/- SD) | {overall['pbw']} | {deterioration['pbw']} | {stable['pbw']} |",
        f"| **Baseline Clinical Physiology & Mechanics** | | | |",
    ]

    for _, label, _ in PHYSIOLOGY_SPECS:
        lines.append(
            f"| {label} | {overall['physiology'][label]} | "
            f"{deterioration['physiology'][label]} | {stable['physiology'][label]} |"
        )

    lines.append("| **Comorbidity Prevalence (%)** | | | |")
    for _, label in COMORBIDITY_SPECS:
        lines.append(
            f"| {label} | {overall['comorbidities'][label]} | "
            f"{deterioration['comorbidities'][label]} | {stable['comorbidities'][label]} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_cohort_table_pipeline(
    cohort_path: Optional[str] = None,
    output_md: Optional[str] = None,
) -> int:
    """
    Executes cohort summary table generation, prints Markdown to stdout,
    saves to outputs/cohort_summary_table.md, and exits with code 0.
    """
    resolved_path = resolve_cohort_path(cohort_path)
    df = pd.read_csv(resolved_path, low_memory=False)

    df_all, df_det, df_stable = stratify_cohort(df)
    overall_m = compute_stratum_metrics(df_all)
    det_m = compute_stratum_metrics(df_det)
    stable_m = compute_stratum_metrics(df_stable)

    md_text = build_markdown_table(overall_m, det_m, stable_m, resolved_path)
    print("")
    print(md_text)

    out_path = Path(output_md) if output_md else DEFAULT_OUTPUT_MD
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md_text, encoding="utf-8")
    print(f"Saved cohort summary table to: {out_path}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Table 1 Markdown summary for MIMIC-IV cohort."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to cohort CSV (default: outputs/processed_mimic_cohort.csv).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save Markdown table (default: outputs/cohort_summary_table.md).",
    )
    args = parser.parse_args()
    ret = run_cohort_table_pipeline(cohort_path=args.input, output_md=args.output)
    sys.exit(ret)


if __name__ == "__main__":
    main()
