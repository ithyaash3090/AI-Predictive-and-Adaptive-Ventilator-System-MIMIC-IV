"""
Class Imbalance Distribution Audit Across 5-Fold PatientGroupKFold Splits.
Loads outputs/respiratory_cohort.csv (with fallback to outputs/processed_mimic_cohort.csv),
evaluates 5-fold PatientGroupKFoldSplitter splits from src/models/trainer.py,
audits per-fold positive deterioration prevalence, patient counts, stay counts,
zero-positive folds, and extreme class skew, and exports a clean Markdown report
to outputs/fold_balance_report.md (zero emojis).

Assigned for Week 5 Task 5.7 (Issue #122) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import PatientGroupKFoldSplitter

DEFAULT_RESPIRATORY_COHORT = Path("outputs") / "respiratory_cohort.csv"
FALLBACK_PROCESSED_COHORT = Path("outputs") / "processed_mimic_cohort.csv"
DEFAULT_OUTPUT_MD = Path("outputs") / "fold_balance_report.md"


def resolve_cohort_path(custom_path: Optional[str] = None) -> Path:
    """
    Resolves cohort CSV path: custom_path -> outputs/respiratory_cohort.csv
    -> outputs/processed_mimic_cohort.csv.
    """
    if custom_path:
        p = Path(custom_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified cohort file not found: {custom_path}")

    if DEFAULT_RESPIRATORY_COHORT.is_file():
        return DEFAULT_RESPIRATORY_COHORT
    if FALLBACK_PROCESSED_COHORT.is_file():
        return FALLBACK_PROCESSED_COHORT

    raise FileNotFoundError(
        f"Neither {DEFAULT_RESPIRATORY_COHORT} nor {FALLBACK_PROCESSED_COHORT} was found."
    )


def audit_patient_group_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    target_col: str = "target_deterioration_lead",
    group_col: str = "subject_id",
    skew_ratio_threshold: float = 2.5,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Runs n_splits PatientGroupKFoldSplitter and audits class balance, patient counts,
    stay counts, zero-positive folds, and extreme class skew across all folds.
    """
    if group_col not in df.columns:
        raise KeyError(f"Missing required group column: '{group_col}'")
    if target_col not in df.columns:
        if "instant_deterioration" in df.columns:
            target_col = "instant_deterioration"
        else:
            raise KeyError(f"Missing required target column: '{target_col}'")

    y_all = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int)
    overall_rows = int(len(df))
    overall_positives = int((y_all == 1).sum())
    overall_prev = (overall_positives / overall_rows) if overall_rows > 0 else 0.0
    overall_patients = int(df[group_col].nunique())
    overall_stays = int(df["stay_id"].nunique()) if "stay_id" in df.columns else 0

    splitter = PatientGroupKFoldSplitter(n_splits=n_splits)
    splits = splitter.split(df, group_col=group_col)

    fold_records: List[Dict[str, Any]] = []
    zero_positive_folds: List[int] = []
    extreme_skew_folds: List[int] = []
    leakage_detected = False

    for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
        val_df = df.iloc[val_idx]
        train_df = df.iloc[train_idx]

        val_subjects = set(val_df[group_col].dropna().unique())
        train_subjects = set(train_df[group_col].dropna().unique())
        overlap = len(val_subjects.intersection(train_subjects))
        if overlap > 0:
            leakage_detected = True

        val_rows = int(len(val_df))
        val_pos = int((y_all.iloc[val_idx] == 1).sum())
        val_neg = val_rows - val_pos
        val_prev = (val_pos / val_rows) if val_rows > 0 else 0.0
        val_patients = int(len(val_subjects))
        val_stays = int(val_df["stay_id"].nunique()) if "stay_id" in val_df.columns else 0

        is_zero_pos = val_pos == 0
        if is_zero_pos:
            zero_positive_folds.append(fold_idx)

        if overall_prev > 0 and val_prev > 0:
            ratio = max(val_prev / overall_prev, overall_prev / val_prev)
            is_extreme_skew = ratio > skew_ratio_threshold
        else:
            ratio = float("inf") if overall_prev > 0 else 1.0
            is_extreme_skew = is_zero_pos

        if is_extreme_skew:
            extreme_skew_folds.append(fold_idx)

        status = "FAIL (Zero Positives)" if is_zero_pos else (
            "WARN (High Skew)" if is_extreme_skew else "PASS"
        )

        fold_records.append({
            "fold": fold_idx,
            "val_rows": val_rows,
            "val_patients": val_patients,
            "val_stays": val_stays,
            "val_positives": val_pos,
            "val_negatives": val_neg,
            "val_prevalence": val_prev,
            "prevalence_diff_pp": (val_prev - overall_prev) * 100.0,
            "skew_ratio": ratio,
            "patient_overlap": overlap,
            "status": status,
        })

    folds_df = pd.DataFrame(fold_records)
    summary = {
        "n_splits": n_splits,
        "target_col": target_col,
        "overall_rows": overall_rows,
        "overall_patients": overall_patients,
        "overall_stays": overall_stays,
        "overall_positives": overall_positives,
        "overall_prevalence": overall_prev,
        "sum_val_rows": int(folds_df["val_rows"].sum()),
        "sum_val_patients": int(folds_df["val_patients"].sum()),
        "sum_val_stays": int(folds_df["val_stays"].sum()),
        "sum_val_positives": int(folds_df["val_positives"].sum()),
        "zero_positive_folds": zero_positive_folds,
        "extreme_skew_folds": extreme_skew_folds,
        "leakage_detected": leakage_detected,
        "passed": (len(zero_positive_folds) == 0) and (not leakage_detected),
    }

    return folds_df, summary


def format_terminal_report(
    folds_df: pd.DataFrame,
    summary: Dict[str, Any],
    source_path: Path,
) -> str:
    """
    Formats structured ASCII fold-balance audit table for terminal display (zero emojis).
    """
    lines: List[str] = []
    sep = "=" * 96
    sub = "-" * 96

    lines.append(sep)
    lines.append("MIMIC-IV 5-FOLD PATIENT-GROUP CROSS-VALIDATION CLASS BALANCE AUDIT")
    lines.append(sep)
    lines.append(f"Source Dataset     : {source_path}")
    lines.append(
        f"Overall Cohort     : {summary['overall_rows']:,} rows | "
        f"{summary['overall_patients']} patients | {summary['overall_stays']} stays | "
        f"{summary['overall_positives']:,} positives ({summary['overall_prevalence']:.2%})"
    )
    lines.append(sub)
    lines.append(
        f"{'Fold':<6} {'Patients':<10} {'Stays':<8} {'Rows':<9} "
        f"{'Positives':<11} {'Prevalence':<12} {'Diff (pp)':<11} {'Status'}"
    )
    lines.append(sub)

    for _, row in folds_df.iterrows():
        lines.append(
            f"F{int(row['fold']):<5} {int(row['val_patients']):<10} {int(row['val_stays']):<8} "
            f"{int(row['val_rows']):<9,} {int(row['val_positives']):<11,} "
            f"{row['val_prevalence']:<11.2%} {row['prevalence_diff_pp']:+9.2f}   {row['status']}"
        )

    lines.append(sub)
    lines.append(
        f"{'TOTAL':<6} {summary['sum_val_patients']:<10} {summary['sum_val_stays']:<8} "
        f"{summary['sum_val_rows']:<9,} {summary['sum_val_positives']:<11,} "
        f"{summary['overall_prevalence']:<11.2%} {'+0.00':>9}   "
        f"{'PASS' if summary['passed'] else 'FAIL'}"
    )
    lines.append(sep)
    return "\n".join(lines)


def generate_markdown_report(
    folds_df: pd.DataFrame,
    summary: Dict[str, Any],
    output_path: Path,
    source_path: Path,
) -> Path:
    """
    Persists fold-balance audit report to Markdown (strictly zero emojis).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# MIMIC-IV 5-Fold PatientGroupKFold Class Balance Audit Report",
        "",
        f"**Source Dataset**: `{source_path}`  ",
        f"**Target Column**: `{summary['target_col']}`  ",
        f"**Overall Cohort**: {summary['overall_rows']:,} rows, {summary['overall_patients']} patients, {summary['overall_stays']} ICU stays, {summary['overall_positives']:,} positive hours ({summary['overall_prevalence']:.2%})  ",
        f"**Zero-Positive Folds**: {len(summary['zero_positive_folds'])}  ",
        f"**Extreme Skew Folds**: {len(summary['extreme_skew_folds'])}  ",
        f"**Patient Leakage Detected**: {'Yes' if summary['leakage_detected'] else 'No'}  ",
        f"**Overall Audit Status**: **{'PASS' if summary['passed'] else 'FAIL'}**",
        "",
        "## Per-Fold Validation Distribution",
        "",
        "| Fold | Patients | ICU Stays | Hourly Rows | Positives | Prevalence | Diff vs Overall (pp) | Status |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for _, row in folds_df.iterrows():
        lines.append(
            f"| Fold {int(row['fold'])} | {int(row['val_patients'])} | {int(row['val_stays'])} | "
            f"{int(row['val_rows']):,} | {int(row['val_positives']):,} | "
            f"{row['val_prevalence']:.2%} | {row['prevalence_diff_pp']:+.2f} | {row['status']} |"
        )

    lines.append(
        f"| **Total** | **{summary['sum_val_patients']}** | **{summary['sum_val_stays']}** | "
        f"**{summary['sum_val_rows']:,}** | **{summary['sum_val_positives']:,}** | "
        f"**{summary['overall_prevalence']:.2%}** | **+0.00** | **{'PASS' if summary['passed'] else 'FAIL'}** |"
    )
    lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_fold_balance_audit(
    cohort_path: Optional[str] = None,
    output_md: Optional[str] = None,
    n_splits: int = 5,
) -> int:
    """
    Executes 5-fold PatientGroupKFold class balance audit and returns 0 on pass.
    """
    resolved_path = resolve_cohort_path(cohort_path)
    df = pd.read_csv(resolved_path, low_memory=False)

    folds_df, summary = audit_patient_group_folds(df, n_splits=n_splits)
    report_text = format_terminal_report(folds_df, summary, resolved_path)
    print("")
    print(report_text)
    print("")

    out_path = Path(output_md) if output_md else DEFAULT_OUTPUT_MD
    generate_markdown_report(folds_df, summary, out_path, resolved_path)
    print(f"Saved fold balance audit report to: {out_path}")

    return 0 if summary["passed"] else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit class imbalance distribution across 5-fold PatientGroupKFold splits."
    )
    parser.add_argument("--input", type=str, default=None, help="Path to cohort CSV.")
    parser.add_argument("--output", type=str, default=None, help="Markdown output report path.")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of GroupKFold splits (default: 5).")
    args = parser.parse_args()

    ret = run_fold_balance_audit(
        cohort_path=args.input,
        output_md=args.output,
        n_splits=args.n_splits,
    )
    sys.exit(ret)


if __name__ == "__main__":
    main()
