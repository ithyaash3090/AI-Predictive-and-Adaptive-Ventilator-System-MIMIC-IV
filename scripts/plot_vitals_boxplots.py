"""
ICU Stay Duration Physiological Trajectory Boxplots.
Buckets hourly clinical observations by ICU stay duration (0-12h, 12-24h, 24-48h, 48h+),
computes quartile and percentile summary statistics (median, IQR, 5th/95th percentiles)
for key respiratory and hemodynamic indicators, prints structured terminal summaries,
and renders multi-panel boxplots to outputs/vitals_duration_boxplots.png.

Assigned for Week 2 Task 2.5 (Issue #52) - Assigned to @bhashinimanju640-star.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Default paths
DEFAULT_COHORT_PATH = Path("outputs") / "processed_mimic_cohort.csv"
FALLBACK_COHORT_PATH = Path("outputs") / "respiratory_cohort.csv"
DEFAULT_OUTPUT_PNG = Path("outputs") / "vitals_duration_boxplots.png"

# Ordered ICU stay duration buckets
TIME_BUCKETS = ["0-12h", "12-24h", "24-48h", "48h+"]

# Six core physiological indicators for multi-panel boxplots
INDICATORS_CONFIG: List[Dict[str, Any]] = [
    {
        "key": "spo2",
        "fallback_keys": [],
        "name": "SpO2",
        "unit": "%",
        "color": "#2a9d8f",
        "clip_range": (50.0, 100.0),
    },
    {
        "key": "sf_ratio",
        "fallback_keys": ["pf_ratio"],
        "name": "SpO2/FiO2 Ratio",
        "unit": "ratio",
        "color": "#457b9d",
        "clip_range": (50.0, 500.0),
    },
    {
        "key": "driving_pressure",
        "fallback_keys": [],
        "name": "Driving Pressure",
        "unit": "cmH2O",
        "color": "#e76f51",
        "clip_range": (1.0, 45.0),
    },
    {
        "key": "respiratory_rate",
        "fallback_keys": [],
        "name": "Respiratory Rate",
        "unit": "bpm",
        "color": "#3a86ff",
        "clip_range": (4.0, 60.0),
    },
    {
        "key": "heart_rate",
        "fallback_keys": [],
        "name": "Heart Rate",
        "unit": "bpm",
        "color": "#e63946",
        "clip_range": (20.0, 220.0),
    },
    {
        "key": "mean_arterial_pressure",
        "fallback_keys": ["map_art", "map_nbp"],
        "name": "Mean Arterial Pressure",
        "unit": "mmHg",
        "color": "#8338ec",
        "clip_range": (20.0, 200.0),
    },
]


def resolve_cohort_path(custom_path: Optional[str] = None) -> Path:
    """
    Resolves input cohort CSV path with fallback priority.
    """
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


def assign_duration_bucket(hours: pd.Series) -> pd.Series:
    """
    Maps numeric `hour_from_intime` values into ordered ICU stay duration buckets:
    - 0-12h:  [0, 12)
    - 12-24h: [12, 24)
    - 24-48h: [24, 48)
    - 48h+:   >= 48
    """
    h = pd.to_numeric(hours, errors="coerce")
    conditions = [
        (h >= 0.0) & (h < 12.0),
        (h >= 12.0) & (h < 24.0),
        (h >= 24.0) & (h < 48.0),
        h >= 48.0,
    ]
    return pd.Series(
        np.select(conditions, TIME_BUCKETS, default="unknown"),
        index=hours.index,
    )


def compute_bucket_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes count, median, Q25, Q75, IQR, 5th percentile, and 95th percentile
    across time buckets for each configured respiratory and hemodynamic indicator.
    """
    if "hour_from_intime" not in df.columns:
        raise ValueError("Input cohort DataFrame must contain 'hour_from_intime' column.")

    work_df = df.copy()
    work_df["duration_bucket"] = assign_duration_bucket(work_df["hour_from_intime"])

    records: List[Dict[str, Any]] = []
    for cfg in INDICATORS_CONFIG:
        col_key = cfg["key"]
        if col_key not in work_df.columns:
            found_fallback = None
            for fb in cfg["fallback_keys"]:
                if fb in work_df.columns:
                    found_fallback = fb
                    break
            if found_fallback is None:
                continue
            col_key = found_fallback

        low, high = cfg["clip_range"]
        series_all = pd.to_numeric(work_df[col_key], errors="coerce")

        for bucket in TIME_BUCKETS:
            sub = series_all[work_df["duration_bucket"] == bucket].dropna()
            sub = sub[(sub >= low) & (sub <= high)]

            if sub.empty:
                records.append({
                    "key": col_key,
                    "indicator": cfg["name"],
                    "unit": cfg["unit"],
                    "bucket": bucket,
                    "count": 0,
                    "median": np.nan,
                    "q25": np.nan,
                    "q75": np.nan,
                    "iqr": np.nan,
                    "p05": np.nan,
                    "p95": np.nan,
                })
            else:
                q25 = float(sub.quantile(0.25))
                q75 = float(sub.quantile(0.75))
                records.append({
                    "key": col_key,
                    "indicator": cfg["name"],
                    "unit": cfg["unit"],
                    "bucket": bucket,
                    "count": int(len(sub)),
                    "median": float(sub.median()),
                    "q25": q25,
                    "q75": q75,
                    "iqr": q75 - q25,
                    "p05": float(sub.quantile(0.05)),
                    "p95": float(sub.quantile(0.95)),
                })

    return pd.DataFrame(records)


def format_terminal_summary(stats_df: pd.DataFrame) -> str:
    """
    Formats structured ASCII summary statistics table for terminal output.
    """
    lines: List[str] = []
    sep = "=" * 94
    sub = "-" * 94

    lines.append(sep)
    lines.append("ICU STAY DURATION PHYSIOLOGICAL TRAJECTORY SUMMARY (MEDIAN, IQR, 5TH/95TH PERCENTILES)")
    lines.append(sep)
    lines.append(
        f"{'Indicator':<24} {'Bucket':<9} {'Count':<8} {'Median':<10} {'IQR':<10} {'P05':<10} {'P95':<10}"
    )
    lines.append(sub)

    for _, row in stats_df.iterrows():
        med_str = f"{row['median']:.2f}" if pd.notna(row["median"]) else "N/A"
        iqr_str = f"{row['iqr']:.2f}" if pd.notna(row["iqr"]) else "N/A"
        p05_str = f"{row['p05']:.2f}" if pd.notna(row["p05"]) else "N/A"
        p95_str = f"{row['p95']:.2f}" if pd.notna(row["p95"]) else "N/A"
        lines.append(
            f"{row['indicator']:<24} {row['bucket']:<9} {int(row['count']):<8,} "
            f"{med_str:<10} {iqr_str:<10} {p05_str:<10} {p95_str:<10}"
        )

    lines.append(sep)
    return "\n".join(lines)


def plot_duration_boxplots(
    df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """
    Renders 2x3 multi-panel boxplots across ICU stay duration buckets (0-12h, 12-24h,
    24-48h, 48h+) and saves to `output_path`. Calls plt.close('all') to release handles.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work_df = df.copy()
    work_df["duration_bucket"] = assign_duration_bucket(work_df["hour_from_intime"])

    fig, axes = plt.subplots(2, 3, figsize=(17, 10), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    axes_flat = axes.flatten()

    for idx, cfg in enumerate(INDICATORS_CONFIG):
        ax = axes_flat[idx]
        ax.set_facecolor("#f8fafc")

        col_key = cfg["key"]
        if col_key not in work_df.columns:
            for fb in cfg["fallback_keys"]:
                if fb in work_df.columns:
                    col_key = fb
                    break

        low, high = cfg["clip_range"]
        bucket_arrays: List[np.ndarray] = []
        bucket_labels: List[str] = []

        if col_key in work_df.columns:
            series_all = pd.to_numeric(work_df[col_key], errors="coerce")
            for bucket in TIME_BUCKETS:
                sub = series_all[work_df["duration_bucket"] == bucket].dropna()
                sub = sub[(sub >= low) & (sub <= high)]
                bucket_arrays.append(sub.to_numpy(dtype=float))
                bucket_labels.append(f"{bucket}\n(n={len(sub):,})")
        else:
            for bucket in TIME_BUCKETS:
                bucket_arrays.append(np.array([], dtype=float))
                bucket_labels.append(f"{bucket}\n(n=0)")

        bp = ax.boxplot(
            bucket_arrays,
            tick_labels=bucket_labels,
            patch_artist=True,
            showfliers=False,
            whis=(5, 95),
            medianprops={"color": "#0f172a", "linewidth": 2.0},
            whiskerprops={"color": "#475569", "linewidth": 1.2, "linestyle": "--"},
            capprops={"color": "#475569", "linewidth": 1.2},
            boxprops={"linewidth": 1.2, "edgecolor": "#334155"},
        )

        for patch in bp["boxes"]:
            patch.set_facecolor(cfg["color"])
            patch.set_alpha(0.70)

        ax.set_title(
            f"{cfg['name']} ({cfg['unit']})",
            fontsize=11.5,
            fontweight="bold",
            color="#1e293b",
            pad=10,
        )
        ax.set_ylabel(cfg["unit"], fontsize=9.5, color="#334155")
        ax.tick_params(axis="x", labelsize=8.5)
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(axis="y", linestyle=":", alpha=0.6, color="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#cbd5e1")

    fig.suptitle(
        "MIMIC-IV Physiological Trajectory Boxplots Across ICU Stay Duration (Whiskers: 5th-95th Pct)",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )

    plt.tight_layout(rect=[0.01, 0.02, 0.99, 0.94])
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close("all")
    return output_path


def run_boxplots_pipeline(
    cohort_path: Optional[str] = None,
    output_path: Optional[str] = None,
) -> int:
    """
    Executes the full ICU duration boxplot pipeline and returns exit code 0.
    """
    resolved_cohort = resolve_cohort_path(cohort_path)
    print(f"Loading cohort time-series from: {resolved_cohort}")
    df = pd.read_csv(resolved_cohort, low_memory=False)

    stats_df = compute_bucket_statistics(df)
    summary_text = format_terminal_summary(stats_df)
    print("")
    print(summary_text)
    print("")

    out_png = Path(output_path) if output_path else DEFAULT_OUTPUT_PNG
    plot_duration_boxplots(df, out_png)
    print(f"Saved ICU duration physiological boxplots to: {out_png}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate physiological trajectory boxplots across ICU stay duration."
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
        help="Path to save boxplots PNG (default: outputs/vitals_duration_boxplots.png).",
    )
    args = parser.parse_args()
    ret = run_boxplots_pipeline(cohort_path=args.input, output_path=args.output)
    sys.exit(ret)


if __name__ == "__main__":
    main()
