"""
Driving Pressure (Delta P = Plateau Pressure - PEEP) Validation & Strain Audit.
Verifies arithmetic consistency and [0, 40] cmH2O clipping bounds between
recomputed (plateau_pressure - peep) and stored driving_pressure across processed
cohort records, stratifies ventilator hours by ARDSNet lung-protective strain
thresholds, flags paradoxical negative deltas (Pplat < PEEP) and missing Pplat,
and outputs structured terminal and Markdown audit reports.

Assigned for Week 3 Task 3.7 (Issue #74) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_PROCESSED_COHORT = Path("outputs") / "processed_mimic_cohort.csv"
DEFAULT_RESPIRATORY_COHORT = Path("outputs") / "respiratory_cohort.csv"
DEFAULT_OUTPUT_MD = Path("outputs") / "driving_pressure_validation.md"

CLIP_MIN_DP = 0.0
CLIP_MAX_DP = 40.0
PROTECTIVE_THRESHOLD = 14.0
ELEVATED_THRESHOLD = 18.0


def validate_driving_pressure_dataframe(
    df: pd.DataFrame,
    cohort_name: str = "processed_mimic_cohort.csv",
    tolerance: float = 1e-4,
) -> Dict[str, Any]:
    """
    Validates Driving Pressure (Delta P = plateau_pressure - peep) arithmetic,
    [0, 40] cmH2O clipping boundaries, ARDSNet lung-protective strain stratification,
    paradoxical negative differences (Pplat < PEEP), and missing Pplat records.
    """
    required = ["plateau_pressure", "peep", "driving_pressure"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {cohort_name}: {missing_cols}")

    pplat = pd.to_numeric(df["plateau_pressure"], errors="coerce")
    peep = pd.to_numeric(df["peep"], errors="coerce")
    stored_dp = pd.to_numeric(df["driving_pressure"], errors="coerce")

    both_present_mask = pplat.notna() & peep.notna()
    missing_pplat_when_peep_present = int((pplat.isna() & peep.notna()).sum())
    missing_pplat_total = int(pplat.isna().sum())

    # Recompute raw and clipped Delta P
    raw_delta_p = pplat[both_present_mask] - peep[both_present_mask]
    clipped_delta_p = raw_delta_p.clip(lower=CLIP_MIN_DP, upper=CLIP_MAX_DP)
    stored_sub = stored_dp[both_present_mask]

    # Paradoxical negative differences (Pplat < PEEP) and extreme (>40)
    negative_delta_mask = raw_delta_p < 0.0
    negative_delta_count = int(negative_delta_mask.sum())
    exceeds_upper_clip_count = int((raw_delta_p > CLIP_MAX_DP).sum())

    # Arithmetic consistency vs stored driving_pressure
    both_valid_for_cmp = clipped_delta_p.notna() & stored_sub.notna()
    abs_diff = (clipped_delta_p[both_valid_for_cmp] - stored_sub[both_valid_for_cmp]).abs()
    arithmetic_mismatches = int((abs_diff > tolerance).sum())
    max_abs_diff = float(abs_diff.max()) if not abs_diff.empty else 0.0

    # Stored driving_pressure out-of-bounds [0, 40] check
    stored_non_null = stored_dp.dropna()
    out_of_clip_bounds = int(
        ((stored_non_null < CLIP_MIN_DP) | (stored_non_null > CLIP_MAX_DP)).sum()
    )

    # ARDSNet lung-protective strain stratification on valid driving pressure hours
    dp_for_strain = stored_non_null
    total_dp_hours = int(len(dp_for_strain))
    protective_cnt = int((dp_for_strain <= PROTECTIVE_THRESHOLD).sum())
    elevated_cnt = int(
        ((dp_for_strain > PROTECTIVE_THRESHOLD) & (dp_for_strain <= ELEVATED_THRESHOLD)).sum()
    )
    severe_cnt = int((dp_for_strain > ELEVATED_THRESHOLD).sum())

    def pct(cnt: int) -> float:
        return (100.0 * cnt / total_dp_hours) if total_dp_hours > 0 else 0.0

    return {
        "cohort_name": cohort_name,
        "total_rows": int(len(df)),
        "both_pplat_peep_present": int(both_present_mask.sum()),
        "stored_dp_count": total_dp_hours,
        "missing_pplat_total": missing_pplat_total,
        "missing_pplat_when_peep_present": missing_pplat_when_peep_present,
        "paradoxical_negative_deltas": negative_delta_count,
        "exceeds_upper_clip": exceeds_upper_clip_count,
        "arithmetic_mismatches": arithmetic_mismatches,
        "max_abs_diff": max_abs_diff,
        "out_of_clip_bounds": out_of_clip_bounds,
        "protective_count": protective_cnt,
        "protective_pct": pct(protective_cnt),
        "elevated_count": elevated_cnt,
        "elevated_pct": pct(elevated_cnt),
        "severe_count": severe_cnt,
        "severe_pct": pct(severe_cnt),
        "median_dp": float(dp_for_strain.median()) if total_dp_hours > 0 else float("nan"),
        "iqr_dp": (
            float(dp_for_strain.quantile(0.75) - dp_for_strain.quantile(0.25))
            if total_dp_hours > 0
            else float("nan")
        ),
        "p95_dp": float(dp_for_strain.quantile(0.95)) if total_dp_hours > 0 else float("nan"),
        "passed": arithmetic_mismatches == 0 and out_of_clip_bounds == 0,
    }


def format_terminal_validation_tables(results: List[Dict[str, Any]]) -> str:
    """
    Formats structured ASCII validation tables for terminal display (zero emojis).
    """
    lines: List[str] = []
    sep = "=" * 96
    sub = "-" * 96

    lines.append(sep)
    lines.append("MIMIC-IV DRIVING PRESSURE (DELTA P = PPLAT - PEEP) VALIDATION & ARDSNET STRAIN AUDIT")
    lines.append(sep)

    for res in results:
        lines.append("")
        lines.append(f"Cohort: {res['cohort_name']} (Total Rows: {res['total_rows']:,})")
        lines.append(sub)
        lines.append("1. Arithmetic Consistency & Boundary Verification [0, 40] cmH2O:")
        lines.append(f"   Records w/ Both Pplat & PEEP:            {res['both_pplat_peep_present']:,}")
        lines.append(f"   Stored Driving Pressure Records:         {res['stored_dp_count']:,}")
        lines.append(f"   Arithmetic Mismatches (>1e-4):           {res['arithmetic_mismatches']:,} (max diff: {res['max_abs_diff']:.6f})")
        lines.append(f"   Out-of-Bounds [0, 40] cmH2O Records:     {res['out_of_clip_bounds']:,}")
        lines.append(f"   Paradoxical Negative (Pplat < PEEP):     {res['paradoxical_negative_deltas']:,}")
        lines.append(f"   Missing Pplat (when PEEP present):       {res['missing_pplat_when_peep_present']:,}")
        lines.append(f"   Median [IQR] / 95th Pct Delta P:         {res['median_dp']:.1f} [{res['iqr_dp']:.1f}] / {res['p95_dp']:.1f} cmH2O")
        lines.append("")
        lines.append("2. ARDSNet Lung-Protective Strain Stratification:")
        lines.append(f"   Protective (<= 14.0 cmH2O):              {res['protective_count']:,} ({res['protective_pct']:.1f}%)")
        lines.append(f"   Elevated Risk (14.0 < DP <= 18.0):       {res['elevated_count']:,} ({res['elevated_pct']:.1f}%)")
        lines.append(f"   Severe Barotrauma Risk (> 18.0 cmH2O):   {res['severe_count']:,} ({res['severe_pct']:.1f}%)")
        lines.append(f"   Validation Status:                       {'PASS' if res['passed'] else 'FAIL'}")
        lines.append(sub)

    lines.append(sep)
    return "\n".join(lines)


def generate_markdown_report(results: List[Dict[str, Any]], output_path: Path) -> Path:
    """
    Persists driving pressure validation and ARDSNet strain report as Markdown (zero emojis).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# MIMIC-IV Driving Pressure Validation & ARDSNet Strain Audit Report",
        "",
        "Validates `Driving Pressure (Delta P) = Plateau Pressure - PEEP` arithmetic consistency, clipping bounds `[0, 40] cmH2O`, paradoxical negative deltas (`Pplat < PEEP`), and ARDSNet lung-protective strain stratification.",
        "",
    ]

    for res in results:
        lines.extend([
            f"## Cohort: `{res['cohort_name']}`",
            "",
            "### 1. Arithmetic & Boundary Integrity",
            "",
            "| Validation Metric | Value |",
            "| :--- | ---: |",
            f"| Total Cohort Rows | {res['total_rows']:,} |",
            f"| Rows with Both Pplat & PEEP | {res['both_pplat_peep_present']:,} |",
            f"| Stored Driving Pressure Records | {res['stored_dp_count']:,} |",
            f"| Arithmetic Mismatches (`|clipped(Pplat-PEEP) - DP| > 1e-4`) | {res['arithmetic_mismatches']:,} |",
            f"| Maximum Absolute Discrepancy (cmH2O) | {res['max_abs_diff']:.6f} |",
            f"| Out-of-Bounds Records (`< 0` or `> 40 cmH2O`) | {res['out_of_clip_bounds']:,} |",
            f"| Paradoxical Negative Deltas (`Pplat < PEEP`) | {res['paradoxical_negative_deltas']:,} |",
            f"| Missing Pplat (when PEEP present) | {res['missing_pplat_when_peep_present']:,} |",
            f"| Validation Status | **{'PASS' if res['passed'] else 'FAIL'}** |",
            "",
            "### 2. ARDSNet Lung-Protective Strain Stratification",
            "",
            "| Strain Category | Threshold | Ventilator Hours | Percentage |",
            "| :--- | :--- | ---: | ---: |",
            f"| Protective | `<= 14.0 cmH2O` | {res['protective_count']:,} | {res['protective_pct']:.1f}% |",
            f"| Elevated Risk | `14.0 < Delta P <= 18.0 cmH2O` | {res['elevated_count']:,} | {res['elevated_pct']:.1f}% |",
            f"| Severe Barotrauma Risk | `> 18.0 cmH2O` | {res['severe_count']:,} | {res['severe_pct']:.1f}% |",
            "",
        ])

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_driving_pressure_validation(
    processed_csv: Optional[str] = None,
    respiratory_csv: Optional[str] = None,
    output_md: Optional[str] = None,
) -> int:
    """
    Executes driving pressure validation across processed cohort CSV(s)
    and returns 0 if all arithmetic/clipping checks pass, 1 otherwise.
    """
    targets: List[Path] = []
    proc_path = Path(processed_csv) if processed_csv else DEFAULT_PROCESSED_COHORT
    if not proc_path.is_file():
        raise FileNotFoundError(f"Primary cohort CSV not found: {proc_path}")
    targets.append(proc_path)

    resp_path = Path(respiratory_csv) if respiratory_csv else DEFAULT_RESPIRATORY_COHORT
    if resp_path.is_file():
        targets.append(resp_path)

    results: List[Dict[str, Any]] = []
    for path in targets:
        df = pd.read_csv(path, low_memory=False)
        results.append(validate_driving_pressure_dataframe(df, cohort_name=path.name))

    summary_text = format_terminal_validation_tables(results)
    print("")
    print(summary_text)
    print("")

    report_path = Path(output_md) if output_md else DEFAULT_OUTPUT_MD
    generate_markdown_report(results, report_path)
    print(f"Saved driving pressure validation report to: {report_path}")

    all_passed = all(r["passed"] for r in results)
    return 0 if all_passed else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate Driving Pressure (Pplat - PEEP) calculations and ARDSNet compliance."
    )
    parser.add_argument("--input", type=str, default=None, help="Primary processed cohort CSV path.")
    parser.add_argument("--respiratory-csv", type=str, default=None, help="Optional respiratory cohort CSV path.")
    parser.add_argument("--output", type=str, default=None, help="Markdown report output path.")
    args = parser.parse_args()

    ret = run_driving_pressure_validation(
        processed_csv=args.input,
        respiratory_csv=args.respiratory_csv,
        output_md=args.output,
    )
    sys.exit(ret)


if __name__ == "__main__":
    main()
