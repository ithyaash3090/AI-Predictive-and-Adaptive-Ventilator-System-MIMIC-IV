"""
Missing Value Imputation Benchmark for ICU Clinical Time-Series.
Compares Global Mean Imputation, Global Median Imputation, and Bounded Temporal
Forward-Fill (capped at clinical limit with stay-median fallback) against a
deterministic holdout mask on SpO2, Heart Rate, Respiratory Rate, MAP, FiO2, and PEEP.

Assigned for Week 2 Task 2.11 (Issue #58) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_COHORT_PATH = Path("outputs") / "processed_mimic_cohort.csv"
DEFAULT_OUTPUT_MD = Path("outputs") / "imputation_benchmark_report.md"

TARGET_PARAMETERS: List[Dict[str, str]] = [
    {"key": "spo2", "name": "SpO2", "unit": "%"},
    {"key": "heart_rate", "name": "Heart Rate", "unit": "bpm"},
    {"key": "respiratory_rate", "name": "Respiratory Rate", "unit": "insp/min"},
    {"key": "mean_arterial_pressure", "name": "MAP", "unit": "mmHg"},
    {"key": "fio2", "name": "FiO2", "unit": "fraction"},
    {"key": "peep", "name": "PEEP", "unit": "cmH2O"},
]


def load_clinical_timeseries(cohort_path: Optional[str] = None) -> pd.DataFrame:
    """
    Loads the processed ICU hourly clinical time-series and sorts chronologically
    within each stay_id.
    """
    path = Path(cohort_path) if cohort_path else DEFAULT_COHORT_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Cohort file not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    sort_cols = [c for c in ["stay_id", "hour_from_intime", "timestamp"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(by=sort_cols).reset_index(drop=True)
    return df


def create_deterministic_mask(
    series: pd.Series,
    mask_fraction: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.Series, pd.Series]:
    """
    Randomly masks `mask_fraction` of non-null observed entries in `series` using
    a deterministic random seed.
    Returns:
        masked_series: Copy of `series` with selected entries replaced by NaN.
        mask_bool: Boolean Series indicating which rows were masked for evaluation.
    """
    if not (0.0 < mask_fraction < 1.0):
        raise ValueError(f"mask_fraction must be in (0, 1), got {mask_fraction}")

    numeric = pd.to_numeric(series, errors="coerce")
    observed_idx = numeric.dropna().index.to_numpy()
    mask_bool = pd.Series(False, index=numeric.index)

    if len(observed_idx) == 0:
        return numeric.copy(), mask_bool

    n_mask = max(1, int(round(len(observed_idx) * mask_fraction)))
    n_mask = min(n_mask, len(observed_idx))

    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(observed_idx, size=n_mask, replace=False)
    mask_bool.loc[chosen_idx] = True

    masked_series = numeric.copy()
    masked_series.loc[chosen_idx] = np.nan
    return masked_series, mask_bool


def impute_global_mean(masked_series: pd.Series) -> pd.Series:
    """Imputes missing values using the global mean of remaining observed entries."""
    mean_val = float(masked_series.mean())
    return masked_series.fillna(mean_val)


def impute_global_median(masked_series: pd.Series) -> pd.Series:
    """Imputes missing values using the global median of remaining observed entries."""
    median_val = float(masked_series.median())
    return masked_series.fillna(median_val)


def impute_bounded_ffill(
    masked_series: pd.Series,
    stay_ids: Optional[pd.Series] = None,
    ffill_limit: int = 6,
) -> pd.Series:
    """
    Imputes missing values using temporal forward-fill within each ICU stay
    (capped at `ffill_limit` hours), falling back to the stay median and finally
    to the global median if an entire stay has no remaining observations.
    """
    global_median = float(masked_series.median())

    if stay_ids is None:
        filled = masked_series.ffill(limit=ffill_limit)
        return filled.fillna(global_median)

    df_tmp = pd.DataFrame({
        "val": masked_series.values,
        "stay_id": stay_ids.values,
    }, index=masked_series.index)

    # Bounded forward-fill within each ICU stay
    ffilled = df_tmp.groupby("stay_id", sort=False)["val"].ffill(limit=ffill_limit)

    # Stay-level median fallback
    stay_medians = df_tmp.groupby("stay_id", sort=False)["val"].transform("median")
    filled = ffilled.fillna(stay_medians)

    # Global median fallback if a stay had 0 observed values remaining
    return filled.fillna(global_median)


def compute_reconstruction_errors(
    y_true: pd.Series,
    y_pred: pd.Series,
    mask_bool: pd.Series,
) -> Tuple[float, float, int]:
    """
    Computes MAE and RMSE reconstruction errors on the masked holdout entries.
    Returns (mae, rmse, count).
    """
    eval_true = y_true.loc[mask_bool].to_numpy(dtype=float)
    eval_pred = y_pred.loc[mask_bool].to_numpy(dtype=float)

    valid = ~(np.isnan(eval_true) | np.isnan(eval_pred))
    eval_true = eval_true[valid]
    eval_pred = eval_pred[valid]

    if len(eval_true) == 0:
        return float("nan"), float("nan"), 0

    errors = eval_pred - eval_true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    return mae, rmse, int(len(eval_true))


def run_benchmark(
    df: pd.DataFrame,
    mask_fraction: float = 0.15,
    ffill_limit: int = 6,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Runs the 3-strategy imputation benchmark across all present TARGET_PARAMETERS.
    Returns:
        results_df: Per-parameter MAE/RMSE comparison DataFrame.
        overall_summary: Aggregated overall MAE/RMSE and winner metrics.
    """
    stay_ids = df["stay_id"] if "stay_id" in df.columns else None
    records: List[Dict[str, Any]] = []

    for idx, spec in enumerate(TARGET_PARAMETERS):
        key = spec["key"]
        if key not in df.columns:
            continue

        y_true = pd.to_numeric(df[key], errors="coerce")
        observed_count = int(y_true.notna().sum())
        if observed_count < 10:
            continue

        # Offset seed per parameter for independent yet reproducible masks
        masked_s, mask_bool = create_deterministic_mask(
            y_true, mask_fraction=mask_fraction, seed=seed + idx
        )

        pred_mean = impute_global_mean(masked_s)
        pred_median = impute_global_median(masked_s)
        pred_ffill = impute_bounded_ffill(masked_s, stay_ids=stay_ids, ffill_limit=ffill_limit)

        mae_mean, rmse_mean, n_eval = compute_reconstruction_errors(y_true, pred_mean, mask_bool)
        mae_med, rmse_med, _ = compute_reconstruction_errors(y_true, pred_median, mask_bool)
        mae_ff, rmse_ff, _ = compute_reconstruction_errors(y_true, pred_ffill, mask_bool)

        best_strategy = min(
            [
                ("Global Mean", mae_mean),
                ("Global Median", mae_med),
                (f"Bounded FFill (limit={ffill_limit}h)", mae_ff),
            ],
            key=lambda x: x[1],
        )[0]

        records.append({
            "key": key,
            "parameter": spec["name"],
            "unit": spec["unit"],
            "observed_count": observed_count,
            "masked_count": n_eval,
            "mean_mae": mae_mean,
            "mean_rmse": rmse_mean,
            "median_mae": mae_med,
            "median_rmse": rmse_med,
            "ffill_mae": mae_ff,
            "ffill_rmse": rmse_ff,
            "best_mae_strategy": best_strategy,
        })

    results_df = pd.DataFrame(records)
    if results_df.empty:
        raise ValueError("No target parameters with sufficient observations found for benchmarking.")

    overall_summary = {
        "total_masked_points": int(results_df["masked_count"].sum()),
        "mask_fraction": mask_fraction,
        "ffill_limit": ffill_limit,
        "seed": seed,
        "overall_mean_mae": float(results_df["mean_mae"].mean()),
        "overall_mean_rmse": float(results_df["mean_rmse"].mean()),
        "overall_median_mae": float(results_df["median_mae"].mean()),
        "overall_median_rmse": float(results_df["median_rmse"].mean()),
        "overall_ffill_mae": float(results_df["ffill_mae"].mean()),
        "overall_ffill_rmse": float(results_df["ffill_rmse"].mean()),
    }

    return results_df, overall_summary


def format_markdown_report(
    results_df: pd.DataFrame,
    overall_summary: Dict[str, Any],
    source_path: Path,
) -> str:
    """
    Formats clean Markdown comparison tables (zero emojis) for terminal display
    and report persistence.
    """
    ff_limit = overall_summary["ffill_limit"]
    mask_pct = overall_summary["mask_fraction"] * 100.0
    total_masked = overall_summary["total_masked_points"]

    lines: List[str] = [
        "# MIMIC-IV Missing Value Imputation Benchmark Report",
        "",
        f"**Source Dataset**: `{source_path}`  ",
        f"**Holdout Masking**: {mask_pct:.1f}% deterministic random mask ({total_masked:,} masked observations, seed={overall_summary['seed']})  ",
        f"**Temporal Forward-Fill Strategy**: Capped at {ff_limit} hours per ICU stay, fallback to stay median (then global median)",
        "",
        "## 1. Per-Parameter Reconstruction Error Comparison (MAE & RMSE)",
        "",
        "| Parameter | Unit | Masked N | Mean MAE | Median MAE | FFill MAE | Mean RMSE | Median RMSE | FFill RMSE | Best (MAE) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for _, row in results_df.iterrows():
        lines.append(
            f"| {row['parameter']} | {row['unit']} | {row['masked_count']:,} | "
            f"{row['mean_mae']:.4f} | {row['median_mae']:.4f} | {row['ffill_mae']:.4f} | "
            f"{row['mean_rmse']:.4f} | {row['median_rmse']:.4f} | {row['ffill_rmse']:.4f} | "
            f"{row['best_mae_strategy']} |"
        )

    lines.extend([
        "",
        "## 2. Overall Average Error Across All Benchmarked Parameters",
        "",
        "| Imputation Strategy | Macro-Average MAE | Macro-Average RMSE |",
        "| :--- | ---: | ---: |",
        f"| Global Mean Imputation | {overall_summary['overall_mean_mae']:.4f} | {overall_summary['overall_mean_rmse']:.4f} |",
        f"| Global Median Imputation | {overall_summary['overall_median_mae']:.4f} | {overall_summary['overall_median_rmse']:.4f} |",
        f"| Bounded Temporal Forward-Fill (limit={ff_limit}h + stay median) | {overall_summary['overall_ffill_mae']:.4f} | {overall_summary['overall_ffill_rmse']:.4f} |",
        "",
    ])

    return "\n".join(lines)


def run_imputation_benchmark_pipeline(
    cohort_path: Optional[str] = None,
    output_md: Optional[str] = None,
    mask_fraction: float = 0.15,
    ffill_limit: int = 6,
    seed: int = 42,
) -> int:
    """
    Executes the full imputation benchmark pipeline, prints Markdown tables,
    writes the report file, and returns exit code 0.
    """
    src_path = Path(cohort_path) if cohort_path else DEFAULT_COHORT_PATH
    df = load_clinical_timeseries(str(src_path))
    results_df, overall_summary = run_benchmark(
        df, mask_fraction=mask_fraction, ffill_limit=ffill_limit, seed=seed
    )

    report_text = format_markdown_report(results_df, overall_summary, src_path)
    print("")
    print(report_text)

    out_path = Path(output_md) if output_md else DEFAULT_OUTPUT_MD
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_text, encoding="utf-8")
    print(f"Saved imputation benchmark report to: {out_path}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark mean, median, and bounded forward-fill imputation on ICU time-series."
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
        help="Path to save Markdown benchmark report (default: outputs/imputation_benchmark_report.md).",
    )
    parser.add_argument(
        "--mask-fraction",
        type=float,
        default=0.15,
        help="Fraction of observed entries to mask for evaluation (default: 0.15).",
    )
    parser.add_argument(
        "--ffill-limit",
        type=int,
        default=6,
        help="Maximum forward-fill window in hours per ICU stay (default: 6).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic masking (default: 42).",
    )

    args = parser.parse_args()
    ret = run_imputation_benchmark_pipeline(
        cohort_path=args.input,
        output_md=args.output,
        mask_fraction=args.mask_fraction,
        ffill_limit=args.ffill_limit,
        seed=args.seed,
    )
    sys.exit(ret)


if __name__ == "__main__":
    main()
