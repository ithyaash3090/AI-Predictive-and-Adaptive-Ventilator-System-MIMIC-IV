"""
Longitudinal Vital Sign & Ventilator Mechanics Trajectories:
Deteriorating vs Stable ICU Stays (0-48h).

Loads extracted hourly cohort time-series from outputs/respiratory_cohort.csv
(with fallback to outputs/processed_mimic_cohort.csv), groups stays by
deterioration status (any target_deterioration_lead == 1 vs stable stays),
computes hourly mean and IQR/std bands across 0-48h from ICU admission for
SpO2, Respiratory Rate, PaO2/FiO2 (or SpO2/FiO2) Ratio, and Driving Pressure,
renders a 2x2 trajectory figure, and saves a zero-emoji Markdown summary.

Outputs:
- outputs/stay_trajectories.png
- outputs/stay_trajectories_report.md

Assigned for Week 4 Task 4.1 (Issue #94).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_COHORT_CANDIDATES = [
    Path("outputs") / "respiratory_cohort.csv",
    Path("outputs") / "processed_mimic_cohort.csv",
]
DEFAULT_OUTPUT_PNG = Path("outputs") / "stay_trajectories.png"
DEFAULT_OUTPUT_MD = Path("outputs") / "stay_trajectories_report.md"

MAX_TRAJECTORY_HOUR = 48

GROUP_DETERIORATING = "Deteriorating"
GROUP_STABLE = "Stable"
GROUP_ORDER = [GROUP_DETERIORATING, GROUP_STABLE]
GROUP_COLORS = {
    GROUP_DETERIORATING: "#d90429",
    GROUP_STABLE: "#2a9d8f",
}

BASE_PARAMETERS: List[Dict[str, object]] = [
    {
        "key": "spo2",
        "name": "SpO2",
        "unit": "%",
        "threshold": 90.0,
        "threshold_label": "Hypoxemia Cutoff (90%)",
    },
    {
        "key": "respiratory_rate",
        "name": "Respiratory Rate",
        "unit": "bpm",
        "threshold": 32.0,
        "threshold_label": "Tachypnea Cutoff (32 bpm)",
    },
    {
        "key": "oxygenation_ratio",
        "name": "PaO2/FiO2 Ratio",
        "unit": "mmHg",
        "threshold": 200.0,
        "threshold_label": "Moderate ARDS Cutoff (200)",
    },
    {
        "key": "driving_pressure",
        "name": "Driving Pressure",
        "unit": "cmH2O",
        "threshold": 18.0,
        "threshold_label": "High Strain Cutoff (18 cmH2O)",
    },
]


def resolve_cohort_path(
    cohort_path: Optional[Path] = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Resolves cohort CSV path, preferring respiratory_cohort.csv then processed_mimic_cohort.csv."""
    if cohort_path is not None:
        candidate = Path(cohort_path)
        if not candidate.is_absolute() and not candidate.is_file():
            candidate = project_root / candidate
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Cohort CSV not found at specified path: {cohort_path}")

    for rel_path in DEFAULT_COHORT_CANDIDATES:
        candidate = project_root / rel_path
        if candidate.is_file():
            return candidate

    checked = ", ".join(str(project_root / p) for p in DEFAULT_COHORT_CANDIDATES)
    raise FileNotFoundError(f"Unable to locate cohort CSV. Checked: {checked}")


def resolve_parameters(
    df: pd.DataFrame,
    oxygenation_metric: str = "auto",
) -> List[Dict[str, object]]:
    """
    Resolves the 4 trajectory parameters against available DataFrame columns,
    supporting pf_ratio with automatic fallback to sf_ratio.
    """
    resolved: List[Dict[str, object]] = []
    for cfg in BASE_PARAMETERS:
        item = dict(cfg)
        if item["key"] == "oxygenation_ratio":
            has_pf = "pf_ratio" in df.columns and pd.to_numeric(df["pf_ratio"], errors="coerce").notna().any()
            has_sf = "sf_ratio" in df.columns and pd.to_numeric(df["sf_ratio"], errors="coerce").notna().any()

            if oxygenation_metric == "sf_ratio" or (oxygenation_metric == "auto" and not has_pf and has_sf):
                item["column"] = "sf_ratio"
                item["name"] = "SpO2/FiO2 Ratio"
                item["unit"] = "ratio"
                item["threshold"] = 180.0
                item["threshold_label"] = "S/F Deterioration Cutoff (180)"
            else:
                item["column"] = "pf_ratio"
                item["name"] = "PaO2/FiO2 Ratio"
                item["unit"] = "mmHg"
                item["threshold"] = 200.0
                item["threshold_label"] = "Moderate ARDS Cutoff (200)"
        else:
            item["column"] = item["key"]
        resolved.append(item)
    return resolved


def assign_stay_deterioration_group(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Classifies each ICU stay (stay_id) as 'Deteriorating' if any row in that stay
    has target_deterioration_lead == 1, otherwise 'Stable'.
    """
    if df.empty:
        out = df.copy()
        out["stay_group"] = pd.Series(dtype=str)
        return out, {"total_stays": 0, "deteriorating_stays": 0, "stable_stays": 0}

    for col in ("stay_id", "hour_from_intime"):
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' missing from cohort DataFrame")

    target_col = "target_deterioration_lead"
    if target_col not in df.columns:
        if "instant_deterioration" in df.columns:
            target_col = "instant_deterioration"
        else:
            raise ValueError("Cohort DataFrame must contain 'target_deterioration_lead'")

    work_df = df.copy()
    work_df["_target_flag"] = pd.to_numeric(work_df[target_col], errors="coerce").fillna(0)
    stay_has_det = work_df.groupby("stay_id")["_target_flag"].transform(lambda s: (s == 1).any())
    work_df["stay_group"] = np.where(stay_has_det, GROUP_DETERIORATING, GROUP_STABLE)
    work_df = work_df.drop(columns=["_target_flag"])

    stay_groups = work_df.groupby("stay_id")["stay_group"].first()
    counts = {
        "total_stays": int(len(stay_groups)),
        "deteriorating_stays": int((stay_groups == GROUP_DETERIORATING).sum()),
        "stable_stays": int((stay_groups == GROUP_STABLE).sum()),
    }
    return work_df, counts


def compute_trajectory_statistics(
    grouped_df: pd.DataFrame,
    parameters: List[Dict[str, object]],
    max_hour: int = MAX_TRAJECTORY_HOUR,
) -> pd.DataFrame:
    """
    Computes hourly trajectory statistics (count, mean, std, median, q25, q75, iqr)
    for hours 0..max_hour stratified by stay_group and parameter.
    """
    work_df = grouped_df.copy()
    work_df["_hour"] = pd.to_numeric(work_df["hour_from_intime"], errors="coerce")
    work_df = work_df.dropna(subset=["_hour"])
    work_df["_hour"] = work_df["_hour"].astype(int)
    work_df = work_df[(work_df["_hour"] >= 0) & (work_df["_hour"] <= max_hour)]

    rows: List[Dict[str, object]] = []
    for param in parameters:
        col = str(param["column"])
        col_exists = col in work_df.columns

        for group_name in GROUP_ORDER:
            grp_df = work_df[work_df["stay_group"] == group_name]
            for hr in range(max_hour + 1):
                if not col_exists or grp_df.empty:
                    vals = pd.Series([], dtype=float)
                else:
                    hr_mask = grp_df["_hour"] == hr
                    vals = pd.to_numeric(grp_df.loc[hr_mask, col], errors="coerce").dropna()

                n_obs = int(len(vals))
                if n_obs == 0:
                    rows.append({
                        "parameter_key": param["key"],
                        "column": col,
                        "parameter_name": param["name"],
                        "unit": param["unit"],
                        "stay_group": group_name,
                        "hour": hr,
                        "count": 0,
                        "mean": np.nan,
                        "std": np.nan,
                        "median": np.nan,
                        "q25": np.nan,
                        "q75": np.nan,
                        "iqr": np.nan,
                    })
                else:
                    q25 = float(vals.quantile(0.25))
                    q75 = float(vals.quantile(0.75))
                    rows.append({
                        "parameter_key": param["key"],
                        "column": col,
                        "parameter_name": param["name"],
                        "unit": param["unit"],
                        "stay_group": group_name,
                        "hour": hr,
                        "count": n_obs,
                        "mean": round(float(vals.mean()), 2),
                        "std": round(float(vals.std()), 2) if n_obs > 1 else 0.0,
                        "median": round(float(vals.median()), 2),
                        "q25": round(q25, 2),
                        "q75": round(q75, 2),
                        "iqr": round(float(q75 - q25), 2),
                    })

    return pd.DataFrame(rows)


def compute_group_summary_table(
    grouped_df: pd.DataFrame,
    parameters: List[Dict[str, object]],
    max_hour: int = MAX_TRAJECTORY_HOUR,
) -> pd.DataFrame:
    """Computes overall 0-max_hour summary statistics comparing Deteriorating vs Stable stays."""
    work_df = grouped_df.copy()
    work_df["_hour"] = pd.to_numeric(work_df["hour_from_intime"], errors="coerce")
    work_df = work_df.dropna(subset=["_hour"])
    work_df = work_df[(work_df["_hour"] >= 0) & (work_df["_hour"] <= max_hour)]

    summary_rows: List[Dict[str, object]] = []
    for param in parameters:
        col = str(param["column"])
        if col not in work_df.columns:
            det_vals = pd.Series([], dtype=float)
            stb_vals = pd.Series([], dtype=float)
        else:
            det_vals = pd.to_numeric(
                work_df.loc[work_df["stay_group"] == GROUP_DETERIORATING, col],
                errors="coerce",
            ).dropna()
            stb_vals = pd.to_numeric(
                work_df.loc[work_df["stay_group"] == GROUP_STABLE, col],
                errors="coerce",
            ).dropna()

        det_mean = round(float(det_vals.mean()), 2) if not det_vals.empty else np.nan
        det_std = round(float(det_vals.std()), 2) if len(det_vals) > 1 else (0.0 if len(det_vals) == 1 else np.nan)
        det_med = round(float(det_vals.median()), 2) if not det_vals.empty else np.nan
        det_iqr = round(float(det_vals.quantile(0.75) - det_vals.quantile(0.25)), 2) if not det_vals.empty else np.nan

        stb_mean = round(float(stb_vals.mean()), 2) if not stb_vals.empty else np.nan
        stb_std = round(float(stb_vals.std()), 2) if len(stb_vals) > 1 else (0.0 if len(stb_vals) == 1 else np.nan)
        stb_med = round(float(stb_vals.median()), 2) if not stb_vals.empty else np.nan
        stb_iqr = round(float(stb_vals.quantile(0.75) - stb_vals.quantile(0.25)), 2) if not stb_vals.empty else np.nan

        delta_mean = round(det_mean - stb_mean, 2) if not np.isnan(det_mean) and not np.isnan(stb_mean) else np.nan

        if len(det_vals) >= 2 and len(stb_vals) >= 2:
            _, p_val = mannwhitneyu(det_vals.values, stb_vals.values, alternative="two-sided")
            p_val = float(p_val)
        else:
            p_val = np.nan

        summary_rows.append({
            "parameter_key": param["key"],
            "parameter_name": param["name"],
            "unit": param["unit"],
            "det_count": int(len(det_vals)),
            "det_mean": det_mean,
            "det_std": det_std,
            "det_median": det_med,
            "det_iqr": det_iqr,
            "stb_count": int(len(stb_vals)),
            "stb_mean": stb_mean,
            "stb_std": stb_std,
            "stb_median": stb_med,
            "stb_iqr": stb_iqr,
            "delta_mean": delta_mean,
            "p_value": p_val,
        })

    return pd.DataFrame(summary_rows)


def render_stay_trajectories(
    traj_df: pd.DataFrame,
    parameters: List[Dict[str, object]],
    stay_counts: Dict[str, int],
    output_path: Path,
    band_type: str = "iqr",
    dpi: int = 300,
) -> Path:
    """
    Renders a 2x2 grid comparing longitudinal vital sign trajectories (0-48h)
    for Deteriorating vs Stable ICU stays with shaded IQR or std bands.
    Calls plt.close('all') in finally so file handles release cleanly.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True, constrained_layout=True)
        axes_flat = axes.flatten()

        band_desc = "IQR (25th-75th Percentile)" if band_type == "iqr" else "Mean +/- 1 Std Dev"
        fig.suptitle(
            f"MIMIC-IV Longitudinal ICU Stay Trajectories (0-48h): Deteriorating (n={stay_counts['deteriorating_stays']}) "
            f"vs Stable (n={stay_counts['stable_stays']}) | Shaded Band: {band_desc}",
            fontsize=14.5,
            fontweight="bold",
        )

        for idx, param in enumerate(parameters):
            if idx >= len(axes_flat):
                break
            ax = axes_flat[idx]
            p_key = str(param["key"])
            sub_p = traj_df[traj_df["parameter_key"] == p_key]

            has_any_data = False
            for group_name in GROUP_ORDER:
                grp = sub_p[(sub_p["stay_group"] == group_name) & (sub_p["count"] > 0)].sort_values("hour")
                if grp.empty:
                    continue
                has_any_data = True
                hrs = grp["hour"].values
                mean_vals = grp["mean"].values
                if band_type == "std":
                    lower = mean_vals - grp["std"].values
                    upper = mean_vals + grp["std"].values
                else:
                    lower = grp["q25"].values
                    upper = grp["q75"].values

                color = GROUP_COLORS[group_name]
                n_stays_grp = (
                    stay_counts["deteriorating_stays"]
                    if group_name == GROUP_DETERIORATING
                    else stay_counts["stable_stays"]
                )
                ax.plot(
                    hrs,
                    mean_vals,
                    color=color,
                    linewidth=2.3,
                    marker="o",
                    markersize=3.2,
                    label=f"{group_name} Stays (n={n_stays_grp}) Mean",
                    zorder=4,
                )
                ax.fill_between(
                    hrs,
                    lower,
                    upper,
                    color=color,
                    alpha=0.18,
                    zorder=2,
                )

            if not has_any_data:
                ax.set_title(f"{param['name']} (No Valid Data)", fontsize=12, fontweight="bold")
                ax.axis("off")
                continue

            threshold = param.get("threshold")
            if threshold is not None:
                ax.axhline(
                    float(threshold),
                    color="#495057",
                    linestyle="--",
                    linewidth=1.3,
                    alpha=0.85,
                    label=str(param.get("threshold_label", "Clinical Threshold")),
                    zorder=3,
                )

            ax.set_title(f"{param['name']} ({param['unit']})", fontsize=13, fontweight="bold", pad=8)
            ax.set_ylabel(f"{param['name']} [{param['unit']}]", fontsize=11, fontweight="semibold")
            if idx >= 2:
                ax.set_xlabel("Hours From ICU Admission (hour_from_intime)", fontsize=11, fontweight="semibold")
            ax.set_xlim(0, MAX_TRAJECTORY_HOUR)
            ax.set_xticks([0, 6, 12, 18, 24, 30, 36, 42, 48])
            ax.grid(True, linestyle="--", alpha=0.45)
            ax.legend(loc="best", fontsize=8.8, framealpha=0.92)

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def format_terminal_summary(
    summary_df: pd.DataFrame,
    stay_counts: Dict[str, int],
    source_path: Optional[Path] = None,
) -> str:
    """Formats deteriorating vs stable stay trajectory comparison for stdout."""
    lines: List[str] = []
    lines.append("=" * 98)
    lines.append("MIMIC-IV LONGITUDINAL VITAL SIGN TRAJECTORIES (0-48H): DETERIORATING VS STABLE STAYS")
    lines.append("Week 4 Task 4.1: Hourly Physiological Comparison Across Deterioration Status")
    lines.append("=" * 98)
    if source_path is not None:
        lines.append(f"[*] Cohort Source:       {source_path.as_posix()}")
    lines.append(
        f"[*] Total Stays:         {stay_counts['total_stays']:,} "
        f"(Deteriorating: {stay_counts['deteriorating_stays']:,} | Stable: {stay_counts['stable_stays']:,})"
    )
    lines.append("-" * 98)
    lines.append(
        f"{'Parameter':<22} {'Unit':<7} "
        f"{'Det Mean (Std)':>16} {'Det Med (IQR)':>15} "
        f"{'Stb Mean (Std)':>16} {'Stb Med (IQR)':>15} {'Delta':>7}"
    )
    lines.append("-" * 98)

    for _, row in summary_df.iterrows():
        det_ms = f"{row['det_mean']:.2f} ({row['det_std']:.2f})" if not np.isnan(row["det_mean"]) else "N/A"
        det_mi = f"{row['det_median']:.1f} ({row['det_iqr']:.1f})" if not np.isnan(row["det_median"]) else "N/A"
        stb_ms = f"{row['stb_mean']:.2f} ({row['stb_std']:.2f})" if not np.isnan(row["stb_mean"]) else "N/A"
        stb_mi = f"{row['stb_median']:.1f} ({row['stb_iqr']:.1f})" if not np.isnan(row["stb_median"]) else "N/A"
        delta_s = f"{row['delta_mean']:+.2f}" if not np.isnan(row["delta_mean"]) else "N/A"

        lines.append(
            f"{str(row['parameter_name']):<22} {str(row['unit']):<7} "
            f"{det_ms:>16} {det_mi:>15} {stb_ms:>16} {stb_mi:>15} {delta_s:>7}"
        )

    lines.append("=" * 98)
    return "\n".join(lines)


def generate_markdown_report(
    summary_df: pd.DataFrame,
    stay_counts: Dict[str, int],
    source_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> str:
    """Generates a zero-emoji Markdown summary report for stay trajectory comparisons."""
    lines: List[str] = []
    lines.append("# Longitudinal ICU Stay Vital Sign Trajectories (0-48h)")
    lines.append("")
    lines.append("> **Week 4 Task 4.1 Deliverable** | Issue: `#94`")
    lines.append("")
    if source_path is not None:
        lines.append(f"- **Cohort Source**: `{source_path.as_posix()}`")
    lines.append(
        f"- **Stay Stratification**: `{stay_counts['total_stays']:,}` total ICU stays "
        f"(`{stay_counts['deteriorating_stays']:,}` Deteriorating with `any target_deterioration_lead == 1`, "
        f"`{stay_counts['stable_stays']:,}` Stable)"
    )
    lines.append("")

    lines.append("## 1. Deteriorating vs Stable Stays Physiological Comparison (0-48h)")
    lines.append("")
    lines.append(
        "| Parameter | Unit | Deteriorating N | Det Mean (Std) | Det Median (IQR) | "
        "Stable N | Stb Mean (Std) | Stb Median (IQR) | Mean Delta | Mann-Whitney p |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for _, row in summary_df.iterrows():
        det_ms = f"{row['det_mean']:.2f} ({row['det_std']:.2f})" if not np.isnan(row["det_mean"]) else "N/A"
        det_mi = f"{row['det_median']:.2f} ({row['det_iqr']:.2f})" if not np.isnan(row["det_median"]) else "N/A"
        stb_ms = f"{row['stb_mean']:.2f} ({row['stb_std']:.2f})" if not np.isnan(row["stb_mean"]) else "N/A"
        stb_mi = f"{row['stb_median']:.2f} ({row['stb_iqr']:.2f})" if not np.isnan(row["stb_median"]) else "N/A"
        delta_s = f"{row['delta_mean']:+.2f}" if not np.isnan(row["delta_mean"]) else "N/A"
        p_s = f"`{row['p_value']:.2e}`" if not np.isnan(row["p_value"]) else "N/A"

        lines.append(
            f"| **{row['parameter_name']}** | `{row['unit']}` | {int(row['det_count']):,} | "
            f"{det_ms} | {det_mi} | {int(row['stb_count']):,} | {stb_ms} | {stb_mi} | {delta_s} | {p_s} |"
        )

    lines.append("")
    lines.append("---")
    lines.append("*Generated by `scripts/plot_stay_trajectories.py` for MIMIC-IV Ventilator System.*")
    lines.append("")

    content = "\n".join(lines)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")

    return content


def run_stay_trajectories(
    cohort_path: Optional[Path] = None,
    output_png: Optional[Path] = None,
    output_md: Optional[Path] = None,
    oxygenation_metric: str = "auto",
    band_type: str = "iqr",
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Executes longitudinal stay trajectory analysis, plotting, and markdown reporting."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png

    target_md = Path(output_md) if output_md else (PROJECT_ROOT / DEFAULT_OUTPUT_MD)
    if not target_md.is_absolute():
        target_md = PROJECT_ROOT / target_md

    try:
        resolved_source = resolve_cohort_path(cohort_path=cohort_path)
        df = pd.read_csv(resolved_source, low_memory=False)
        grouped_df, stay_counts = assign_stay_deterioration_group(df)
    except Exception as exc:
        print(f"[ERROR] Failed to process cohort dataset: {exc}", file=sys.stderr)
        return 1

    if grouped_df.empty:
        print(f"[ERROR] Cohort dataset is empty: {resolved_source}", file=sys.stderr)
        return 1

    parameters = resolve_parameters(grouped_df, oxygenation_metric=oxygenation_metric)
    traj_df = compute_trajectory_statistics(grouped_df, parameters=parameters)
    summary_df = compute_group_summary_table(grouped_df, parameters=parameters)

    if not quiet:
        print(format_terminal_summary(summary_df, stay_counts, source_path=resolved_source))

    render_stay_trajectories(
        traj_df,
        parameters,
        stay_counts,
        output_path=target_png,
        band_type=band_type,
        dpi=dpi,
    )
    generate_markdown_report(
        summary_df,
        stay_counts,
        source_path=resolved_source,
        output_path=target_md,
    )

    if not quiet:
        print(f"\n[INFO] Trajectory plot saved cleanly to: {target_png.as_posix()}")
        print(f"[INFO] Trajectory report saved cleanly to: {target_md.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot longitudinal vital sign trajectories for deteriorating vs stable ICU stays."
    )
    parser.add_argument(
        "--cohort-path",
        type=Path,
        default=None,
        help="Path to cohort CSV (defaults to outputs/respiratory_cohort.csv or outputs/processed_mimic_cohort.csv).",
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=None,
        help="Output PNG figure path (default: outputs/stay_trajectories.png).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Output Markdown report path (default: outputs/stay_trajectories_report.md).",
    )
    parser.add_argument(
        "--oxygenation-metric",
        choices=["auto", "pf_ratio", "sf_ratio"],
        default="auto",
        help="Oxygenation ratio column to plot (default: auto, prefers pf_ratio).",
    )
    parser.add_argument(
        "--band",
        choices=["iqr", "std"],
        default="iqr",
        help="Shaded variability band around mean trajectory (default: iqr).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output PNG resolution in DPI (default: 300).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress terminal summary output.",
    )
    args = parser.parse_args()

    exit_code = run_stay_trajectories(
        cohort_path=args.cohort_path,
        output_png=args.output_png,
        output_md=args.output_md,
        oxygenation_metric=args.oxygenation_metric,
        band_type=args.band,
        dpi=args.dpi,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
