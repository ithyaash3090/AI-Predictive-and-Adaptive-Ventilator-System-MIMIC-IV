"""
Distribution Shift Analysis: Raw Hourly Vitals vs 3-Hour Rolling Aggregates.

Computes strictly causal 3-hour rolling features using src/features/rolling.py
on outputs/respiratory_cohort.csv (with fallback to outputs/processed_mimic_cohort.csv),
quantifies variance reduction, skewness, IQR, and Kolmogorov-Smirnov (KS) shift
between raw hourly vitals and 3-hour rolling mean features, renders a 2x3
comparative density/histogram figure, and writes a zero-emoji Markdown report.

Outputs:
- outputs/feature_distributions.png
- outputs/feature_distributions_report.md

Assigned for Week 4 Task 4.5 (Issue #98).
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
from scipy.stats import gaussian_kde, ks_2samp, skew

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.features.rolling import DEFAULT_ROLLING_COLUMNS, generate_rolling_features
except ModuleNotFoundError:
    DEFAULT_ROLLING_COLUMNS: Tuple[str, ...] = (
        "spo2",
        "heart_rate",
        "respiratory_rate",
        "pf_ratio",
        "sf_ratio",
        "driving_pressure",
    )

    def generate_rolling_features(
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        window_hours: int = 3,
        min_periods: int = 1,
        fillna_single_obs_std: bool = True,
    ) -> pd.DataFrame:
        """Fallback causal per-stay rolling mean/std generator when src.features.rolling is absent."""
        if "stay_id" not in df.columns:
            raise KeyError("Input DataFrame must contain 'stay_id' column.")
        target_cols = list(columns) if columns is not None else list(DEFAULT_ROLLING_COLUMNS)
        present_cols = [c for c in target_cols if c in df.columns]
        result = df.copy()
        if df.empty or not present_cols:
            for col in present_cols:
                result[f"{col}_roll{window_hours}h_mean"] = np.nan
                result[f"{col}_roll{window_hours}h_std"] = np.nan
            return result
        sort_keys = ["stay_id", "hour_from_intime"] if "hour_from_intime" in df.columns else ["stay_id"]
        sorted_df = df.sort_values(by=sort_keys, kind="mergesort")
        for col in present_cols:
            numeric_col = pd.to_numeric(sorted_df[col], errors="coerce")
            rolled = numeric_col.groupby(sorted_df["stay_id"], sort=False).rolling(
                window=window_hours,
                min_periods=min_periods,
            )
            roll_mean = rolled.mean().droplevel(0)
            roll_std = rolled.std(ddof=1).droplevel(0)
            if fillna_single_obs_std:
                single_obs_mask = roll_mean.notna() & roll_std.isna()
                roll_std = roll_std.where(~single_obs_mask, 0.0)
            result.loc[sorted_df.index, f"{col}_roll{window_hours}h_mean"] = roll_mean.values
            result.loc[sorted_df.index, f"{col}_roll{window_hours}h_std"] = roll_std.values
        return result

DEFAULT_COHORT_CANDIDATES = [
    Path("outputs") / "respiratory_cohort.csv",
    Path("outputs") / "processed_mimic_cohort.csv",
]
DEFAULT_OUTPUT_PNG = Path("outputs") / "feature_distributions.png"
DEFAULT_OUTPUT_MD = Path("outputs") / "feature_distributions_report.md"

FEATURE_DISPLAY_META: Dict[str, Tuple[str, str]] = {
    "spo2": ("SpO2", "%"),
    "heart_rate": ("Heart Rate", "bpm"),
    "respiratory_rate": ("Respiratory Rate", "bpm"),
    "pf_ratio": ("PaO2/FiO2 Ratio", "mmHg"),
    "sf_ratio": ("SpO2/FiO2 Ratio", "ratio"),
    "driving_pressure": ("Driving Pressure", "cmH2O"),
}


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


def compute_distribution_shifts(
    df_with_rolling: pd.DataFrame,
    columns: Optional[List[str]] = None,
    window_hours: int = 3,
) -> pd.DataFrame:
    """
    Computes variance reduction, skewness, IQR, and two-sample KS shift
    between raw hourly vitals and <col>_roll{window_hours}h_mean aggregates.
    """
    target_cols = list(columns) if columns is not None else list(DEFAULT_ROLLING_COLUMNS)
    rows: List[Dict[str, object]] = []

    for col in target_cols:
        roll_col = f"{col}_roll{window_hours}h_mean"
        display_name, unit = FEATURE_DISPLAY_META.get(col, (col, ""))

        if col not in df_with_rolling.columns or roll_col not in df_with_rolling.columns:
            continue

        raw_vals = pd.to_numeric(df_with_rolling[col], errors="coerce").dropna().values
        roll_vals = pd.to_numeric(df_with_rolling[roll_col], errors="coerce").dropna().values

        if len(raw_vals) < 2 or len(roll_vals) < 2:
            rows.append({
                "column": col,
                "roll_column": roll_col,
                "feature_name": display_name,
                "unit": unit,
                "raw_count": int(len(raw_vals)),
                "roll_count": int(len(roll_vals)),
                "raw_var": np.nan,
                "roll_var": np.nan,
                "variance_reduction_pct": np.nan,
                "raw_iqr": np.nan,
                "roll_iqr": np.nan,
                "raw_skew": np.nan,
                "roll_skew": np.nan,
                "ks_stat": np.nan,
                "ks_pvalue": np.nan,
            })
            continue

        raw_var = float(np.var(raw_vals, ddof=1))
        roll_var = float(np.var(roll_vals, ddof=1))
        var_red_pct = ((raw_var - roll_var) / raw_var * 100.0) if raw_var > 0 else 0.0

        raw_iqr = float(np.percentile(raw_vals, 75) - np.percentile(raw_vals, 25))
        roll_iqr = float(np.percentile(roll_vals, 75) - np.percentile(roll_vals, 25))

        raw_skew = float(skew(raw_vals)) if np.std(raw_vals) > 0 else 0.0
        roll_skew = float(skew(roll_vals)) if np.std(roll_vals) > 0 else 0.0

        ks_res = ks_2samp(raw_vals, roll_vals)

        rows.append({
            "column": col,
            "roll_column": roll_col,
            "feature_name": display_name,
            "unit": unit,
            "raw_count": int(len(raw_vals)),
            "roll_count": int(len(roll_vals)),
            "raw_var": round(raw_var, 2),
            "roll_var": round(roll_var, 2),
            "variance_reduction_pct": round(var_red_pct, 2),
            "raw_iqr": round(raw_iqr, 2),
            "roll_iqr": round(roll_iqr, 2),
            "raw_skew": round(raw_skew, 3),
            "roll_skew": round(roll_skew, 3),
            "ks_stat": round(float(ks_res.statistic), 4),
            "ks_pvalue": float(ks_res.pvalue),
        })

    return pd.DataFrame(rows)


def render_feature_distributions(
    df_with_rolling: pd.DataFrame,
    shift_df: pd.DataFrame,
    output_path: Path,
    dpi: int = 300,
) -> Path:
    """
    Renders a 2x3 grid of comparative density/histogram subplots overlaying
    raw hourly vitals vs 3-hour rolling mean features.
    Calls plt.close('all') in finally to release file handles cleanly.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        n_panels = max(len(shift_df), 1)
        ncols = 3
        nrows = int(np.ceil(n_panels / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(18, 5.5 * nrows), constrained_layout=True)
        axes_flat = np.atleast_1d(axes).flatten()

        fig.suptitle(
            "MIMIC-IV Distribution Shift Analysis: Raw Hourly Vitals vs 3-Hour Causal Rolling Means",
            fontsize=15.5,
            fontweight="bold",
        )

        for idx, (_, row) in enumerate(shift_df.iterrows()):
            if idx >= len(axes_flat):
                break
            ax = axes_flat[idx]
            col = str(row["column"])
            roll_col = str(row["roll_column"])

            raw_vals = pd.to_numeric(df_with_rolling[col], errors="coerce").dropna().values
            roll_vals = pd.to_numeric(df_with_rolling[roll_col], errors="coerce").dropna().values

            if len(raw_vals) < 2 or len(roll_vals) < 2:
                ax.set_title(f"{row['feature_name']} (Insufficient Data)", fontsize=12, fontweight="bold")
                ax.axis("off")
                continue

            combined_low = float(min(np.percentile(raw_vals, 0.5), np.percentile(roll_vals, 0.5)))
            combined_high = float(max(np.percentile(raw_vals, 99.5), np.percentile(roll_vals, 99.5)))
            bins = np.linspace(combined_low, combined_high, 36)

            ax.hist(
                raw_vals,
                bins=bins,
                density=True,
                alpha=0.38,
                color="#457b9d",
                edgecolor="white",
                linewidth=0.6,
                label="Raw Hourly",
            )
            ax.hist(
                roll_vals,
                bins=bins,
                density=True,
                alpha=0.38,
                color="#d90429",
                edgecolor="white",
                linewidth=0.6,
                label="3h Rolling Mean",
            )

            x_grid = np.linspace(combined_low, combined_high, 250)
            try:
                if np.std(raw_vals) > 0:
                    ax.plot(x_grid, gaussian_kde(raw_vals)(x_grid), color="#1d3557", linewidth=2.0, label="Raw KDE")
                if np.std(roll_vals) > 0:
                    ax.plot(x_grid, gaussian_kde(roll_vals)(x_grid), color="#9d0208", linewidth=2.0, linestyle="--", label="3h Roll KDE")
            except Exception:
                pass

            stats_card = (
                f"Var Red: {row['variance_reduction_pct']:+.1f}%\n"
                f"IQR: {row['raw_iqr']:.1f} -> {row['roll_iqr']:.1f}\n"
                f"Skew: {row['raw_skew']:.2f} -> {row['roll_skew']:.2f}\n"
                f"KS D: {row['ks_stat']:.4f} (p={row['ks_pvalue']:.1e})"
            )
            ax.text(
                0.97,
                0.95,
                stats_card,
                transform=ax.transAxes,
                fontsize=8.5,
                va="top",
                ha="right",
                bbox={
                    "boxstyle": "round,pad=0.4",
                    "facecolor": "white",
                    "edgecolor": "#adb5bd",
                    "alpha": 0.92,
                },
            )

            ax.set_title(f"{row['feature_name']} ({row['unit']})", fontsize=12.5, fontweight="bold")
            ax.set_xlabel(f"{row['feature_name']} [{row['unit']}]", fontsize=10.5)
            ax.set_ylabel("Probability Density", fontsize=10.5)
            ax.grid(True, linestyle="--", alpha=0.45)
            ax.legend(loc="upper left", fontsize=8.0, framealpha=0.9)

        for extra_idx in range(len(shift_df), len(axes_flat)):
            axes_flat[extra_idx].axis("off")

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def format_terminal_summary(
    shift_df: pd.DataFrame,
    source_path: Optional[Path] = None,
) -> str:
    """Formats distribution shift metrics into a clean terminal table."""
    lines: List[str] = []
    lines.append("=" * 98)
    lines.append("MIMIC-IV FEATURE DISTRIBUTION SHIFT ANALYSIS: RAW VITALS VS 3H ROLLING MEANS")
    lines.append("Week 4 Task 4.5: Variance Reduction, Skewness, IQR & Kolmogorov-Smirnov Shift")
    lines.append("=" * 98)
    if source_path is not None:
        lines.append(f"[*] Cohort Source: {source_path.as_posix()}")
        lines.append("-" * 98)

    lines.append(
        f"{'Feature':<20} {'Var Red %':>10} {'Raw IQR':>9} {'Roll IQR':>9} "
        f"{'Raw Skew':>9} {'Roll Skew':>10} {'KS Stat':>9} {'KS p-val':>12}"
    )
    lines.append("-" * 98)

    for _, row in shift_df.iterrows():
        if np.isnan(row["variance_reduction_pct"]):
            continue
        lines.append(
            f"{str(row['feature_name']):<20} "
            f"{row['variance_reduction_pct']:>+9.2f}% "
            f"{row['raw_iqr']:>9.2f} "
            f"{row['roll_iqr']:>9.2f} "
            f"{row['raw_skew']:>9.3f} "
            f"{row['roll_skew']:>10.3f} "
            f"{row['ks_stat']:>9.4f} "
            f"{row['ks_pvalue']:>12.2e}"
        )

    lines.append("=" * 98)
    return "\n".join(lines)


def generate_markdown_report(
    shift_df: pd.DataFrame,
    source_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> str:
    """Generates a zero-emoji Markdown distribution shift report."""
    lines: List[str] = []
    lines.append("# Feature Distribution Shift Analysis: Raw Vitals vs 3-Hour Rolling Means")
    lines.append("")
    lines.append("> **Week 4 Task 4.5 Deliverable** | Issue: `#98`")
    lines.append("")
    if source_path is not None:
        lines.append(f"- **Cohort Source**: `{source_path.as_posix()}`")
    lines.append("- **Rolling Generator**: `src/features/rolling.py::generate_rolling_features(..., window_hours=3)`")
    lines.append("")

    lines.append("## 1. Distribution Shift Metrics Summary")
    lines.append("")
    lines.append(
        "| Feature | Unit | Raw Var | 3h Roll Var | Variance Reduction | "
        "Raw IQR | 3h Roll IQR | Raw Skew | 3h Roll Skew | KS Statistic | KS p-value |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for _, row in shift_df.iterrows():
        if np.isnan(row["variance_reduction_pct"]):
            continue
        lines.append(
            f"| **{row['feature_name']}** | `{row['unit']}` | {row['raw_var']:.2f} | {row['roll_var']:.2f} | "
            f"`{row['variance_reduction_pct']:+.2f}%` | {row['raw_iqr']:.2f} | {row['roll_iqr']:.2f} | "
            f"{row['raw_skew']:.3f} | {row['roll_skew']:.3f} | {row['ks_stat']:.4f} | `{row['ks_pvalue']:.2e}` |"
        )

    lines.append("")
    lines.append("---")
    lines.append("*Generated by `scripts/plot_feature_distributions.py` for MIMIC-IV Ventilator System.*")
    lines.append("")

    content = "\n".join(lines)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")

    return content


def run_feature_distribution_analysis(
    cohort_path: Optional[Path] = None,
    output_png: Optional[Path] = None,
    output_md: Optional[Path] = None,
    window_hours: int = 3,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Executes rolling feature generation, distribution shift analysis, plotting, and reporting."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png

    target_md = Path(output_md) if output_md else (PROJECT_ROOT / DEFAULT_OUTPUT_MD)
    if not target_md.is_absolute():
        target_md = PROJECT_ROOT / target_md

    try:
        resolved_source = resolve_cohort_path(cohort_path=cohort_path)
        df = pd.read_csv(resolved_source, low_memory=False)
        df_rolled = generate_rolling_features(df, window_hours=window_hours)
    except Exception as exc:
        print(f"[ERROR] Failed to compute rolling feature distributions: {exc}", file=sys.stderr)
        return 1

    shift_df = compute_distribution_shifts(df_rolled, window_hours=window_hours)
    if shift_df.empty:
        print("[ERROR] No matching rolling features found for distribution shift analysis.", file=sys.stderr)
        return 1

    if not quiet:
        print(format_terminal_summary(shift_df, source_path=resolved_source))

    render_feature_distributions(df_rolled, shift_df, output_path=target_png, dpi=dpi)
    generate_markdown_report(shift_df, source_path=resolved_source, output_path=target_md)

    if not quiet:
        print(f"\n[INFO] Distribution plot saved cleanly to: {target_png.as_posix()}")
        print(f"[INFO] Distribution report saved cleanly to: {target_md.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze distribution shifts between raw hourly vitals and 3h rolling aggregates."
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
        help="Output PNG figure path (default: outputs/feature_distributions.png).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Output Markdown report path (default: outputs/feature_distributions_report.md).",
    )
    parser.add_argument(
        "--window-hours",
        type=int,
        default=3,
        help="Causal rolling window length in hours (default: 3).",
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

    exit_code = run_feature_distribution_analysis(
        cohort_path=args.cohort_path,
        output_png=args.output_png,
        output_md=args.output_md,
        window_hours=args.window_hours,
        dpi=args.dpi,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
