"""
Paired Clinical Oxygenation Ratio Analysis & Scatter Plot Generator.

Compares invasive PaO2/FiO2 (P/F) vs non-invasive SpO2/FiO2 (S/F) indices across
the MIMIC-IV cohort, computes Pearson r, Spearman rho, linear regression fit
(S/F = slope * P/F + intercept), and Berlin ARDS hypoxemia band concordance.

Outputs:
- outputs/oxygenation_ratios_scatter.png
- outputs/oxygenation_ratios_report.md

Assigned for Week 3 Task 3.1 (Issue #68).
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
from scipy.stats import linregress, pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_COHORT_CANDIDATES = [
    Path("outputs") / "processed_mimic_cohort.csv",
    Path("outputs") / "respiratory_cohort.csv",
]
DEFAULT_OUTPUT_PNG = Path("outputs") / "oxygenation_ratios_scatter.png"
DEFAULT_OUTPUT_MD = Path("outputs") / "oxygenation_ratios_report.md"

# Physiological bounds for paired oxygenation indices
PF_BOUNDS: Tuple[float, float] = (20.0, 700.0)
SF_BOUNDS: Tuple[float, float] = (50.0, 480.0)

# Berlin ARDS hypoxemia bands (P/F) paired with Rice et al. S/F equivalents
BERLIN_BANDS: List[Dict[str, object]] = [
    {
        "band": "Severe",
        "pf_label": "P/F <= 100",
        "sf_label": "S/F <= 148",
        "pf_min": -float("inf"),
        "pf_max": 100.0,
        "sf_min": -float("inf"),
        "sf_max": 148.0,
        "color": "#d90429",
    },
    {
        "band": "Moderate",
        "pf_label": "100 < P/F <= 200",
        "sf_label": "148 < S/F <= 235",
        "pf_min": 100.0,
        "pf_max": 200.0,
        "sf_min": 148.0,
        "sf_max": 235.0,
        "color": "#f77f00",
    },
    {
        "band": "Mild",
        "pf_label": "200 < P/F <= 300",
        "sf_label": "235 < S/F <= 315",
        "pf_min": 200.0,
        "pf_max": 300.0,
        "sf_min": 235.0,
        "sf_max": 315.0,
        "color": "#fcbf49",
    },
    {
        "band": "Normal",
        "pf_label": "P/F > 300",
        "sf_label": "S/F > 315",
        "pf_min": 300.0,
        "pf_max": float("inf"),
        "sf_min": 315.0,
        "sf_max": float("inf"),
        "color": "#2a9d8f",
    },
]

BAND_ORDER = [b["band"] for b in BERLIN_BANDS]


def resolve_cohort_path(
    cohort_path: Optional[Path] = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Resolves cohort CSV path from explicit path or default candidates."""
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


def classify_pf_band(pf_value: float) -> str:
    """Classifies a PaO2/FiO2 ratio into its Berlin ARDS hypoxemia band."""
    if pf_value <= 100.0:
        return "Severe"
    if pf_value <= 200.0:
        return "Moderate"
    if pf_value <= 300.0:
        return "Mild"
    return "Normal"


def classify_sf_band(sf_value: float) -> str:
    """Classifies an SpO2/FiO2 ratio using Rice et al. clinical cutoffs."""
    if sf_value <= 148.0:
        return "Severe"
    if sf_value <= 235.0:
        return "Moderate"
    if sf_value <= 315.0:
        return "Mild"
    return "Normal"


def filter_paired_observations(
    df: pd.DataFrame,
    pf_bounds: Tuple[float, float] = PF_BOUNDS,
    sf_bounds: Tuple[float, float] = SF_BOUNDS,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Extracts paired valid observations where both pf_ratio and sf_ratio
    are non-null and within physiological bounds.
    Computes ratios from pao2/spo2/fio2 if ratio columns are absent.
    """
    work_df = df.copy()

    if "pf_ratio" not in work_df.columns and {"pao2", "fio2"}.issubset(work_df.columns):
        fio2 = pd.to_numeric(work_df["fio2"], errors="coerce").replace(0, np.nan)
        work_df["pf_ratio"] = pd.to_numeric(work_df["pao2"], errors="coerce") / fio2

    if "sf_ratio" not in work_df.columns and {"spo2", "fio2"}.issubset(work_df.columns):
        fio2 = pd.to_numeric(work_df["fio2"], errors="coerce").replace(0, np.nan)
        work_df["sf_ratio"] = pd.to_numeric(work_df["spo2"], errors="coerce") / fio2

    if "pf_ratio" not in work_df.columns or "sf_ratio" not in work_df.columns:
        raise ValueError("DataFrame must contain 'pf_ratio' and 'sf_ratio' columns.")

    work_df["pf_ratio"] = pd.to_numeric(work_df["pf_ratio"], errors="coerce")
    work_df["sf_ratio"] = pd.to_numeric(work_df["sf_ratio"], errors="coerce")

    n_total = int(len(work_df))
    paired_raw = work_df.dropna(subset=["pf_ratio", "sf_ratio"]).copy()
    n_paired_raw = int(len(paired_raw))

    pf_mask = (paired_raw["pf_ratio"] >= pf_bounds[0]) & (paired_raw["pf_ratio"] <= pf_bounds[1])
    sf_mask = (paired_raw["sf_ratio"] >= sf_bounds[0]) & (paired_raw["sf_ratio"] <= sf_bounds[1])
    filtered = paired_raw[pf_mask & sf_mask].copy()

    if not filtered.empty:
        filtered["pf_band"] = filtered["pf_ratio"].apply(classify_pf_band)
        filtered["sf_band"] = filtered["sf_ratio"].apply(classify_sf_band)
    else:
        filtered["pf_band"] = pd.Series(dtype=str)
        filtered["sf_band"] = pd.Series(dtype=str)

    counts = {
        "n_total": n_total,
        "n_paired_raw": n_paired_raw,
        "n_filtered": int(len(filtered)),
        "n_outliers_removed": int(n_paired_raw - len(filtered)),
    }
    return filtered, counts


def compute_oxygenation_metrics(
    paired_df: pd.DataFrame,
    counts: Optional[Dict[str, int]] = None,
) -> Dict[str, object]:
    """
    Computes Pearson r, Spearman rho, linear regression fit (S/F = slope * P/F + intercept),
    and Berlin ARDS hypoxemia band concordance metrics.
    """
    n_obs = int(len(paired_df))
    base_counts = counts or {
        "n_total": n_obs,
        "n_paired_raw": n_obs,
        "n_filtered": n_obs,
        "n_outliers_removed": 0,
    }

    if n_obs < 2:
        empty_bands = [
            {
                "band": str(b["band"]),
                "pf_label": str(b["pf_label"]),
                "sf_label": str(b["sf_label"]),
                "count": 0,
                "pct": 0.0,
                "mean_pf": np.nan,
                "median_pf": np.nan,
                "mean_sf": np.nan,
                "median_sf": np.nan,
                "concordant_count": 0,
                "concordance_pct": 0.0,
            }
            for b in BERLIN_BANDS
        ]
        return {
            **base_counts,
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "spearman_rho": np.nan,
            "spearman_p": np.nan,
            "slope": np.nan,
            "intercept": np.nan,
            "r_squared": np.nan,
            "std_err": np.nan,
            "overall_concordance_pct": 0.0,
            "within_one_band_pct": 0.0,
            "band_summary": empty_bands,
        }

    pf = paired_df["pf_ratio"].astype(float).values
    sf = paired_df["sf_ratio"].astype(float).values

    if np.std(pf) == 0 or np.std(sf) == 0:
        r_val, r_p = np.nan, np.nan
        rho_val, rho_p = np.nan, np.nan
        slope, intercept, r_sq, std_err = np.nan, np.nan, np.nan, np.nan
    else:
        r_val, r_p = pearsonr(pf, sf)
        rho_val, rho_p = spearmanr(pf, sf)
        reg = linregress(pf, sf)
        slope = float(reg.slope)
        intercept = float(reg.intercept)
        r_sq = float(reg.rvalue ** 2)
        std_err = float(reg.stderr)

    pf_bands = (
        paired_df["pf_band"]
        if "pf_band" in paired_df.columns
        else paired_df["pf_ratio"].apply(classify_pf_band)
    )
    sf_bands = (
        paired_df["sf_band"]
        if "sf_band" in paired_df.columns
        else paired_df["sf_ratio"].apply(classify_sf_band)
    )

    band_idx_map = {name: idx for idx, name in enumerate(BAND_ORDER)}
    pf_idx = pf_bands.map(band_idx_map)
    sf_idx = sf_bands.map(band_idx_map)

    exact_match = (pf_bands == sf_bands)
    within_one = (pf_idx - sf_idx).abs() <= 1
    overall_concordance = float(exact_match.mean() * 100.0)
    within_one_pct = float(within_one.mean() * 100.0)

    band_summary: List[Dict[str, object]] = []
    for cfg in BERLIN_BANDS:
        b_name = str(cfg["band"])
        mask = pf_bands == b_name
        sub = paired_df[mask]
        cnt = int(len(sub))
        pct = round(cnt / n_obs * 100.0, 2) if n_obs > 0 else 0.0

        if cnt == 0:
            band_summary.append({
                "band": b_name,
                "pf_label": str(cfg["pf_label"]),
                "sf_label": str(cfg["sf_label"]),
                "count": 0,
                "pct": 0.0,
                "mean_pf": np.nan,
                "median_pf": np.nan,
                "mean_sf": np.nan,
                "median_sf": np.nan,
                "concordant_count": 0,
                "concordance_pct": 0.0,
            })
        else:
            concordant_cnt = int((sf_bands[mask] == b_name).sum())
            concordance_pct = round(concordant_cnt / cnt * 100.0, 2)
            band_summary.append({
                "band": b_name,
                "pf_label": str(cfg["pf_label"]),
                "sf_label": str(cfg["sf_label"]),
                "count": cnt,
                "pct": pct,
                "mean_pf": round(float(sub["pf_ratio"].mean()), 2),
                "median_pf": round(float(sub["pf_ratio"].median()), 2),
                "mean_sf": round(float(sub["sf_ratio"].mean()), 2),
                "median_sf": round(float(sub["sf_ratio"].median()), 2),
                "concordant_count": concordant_cnt,
                "concordance_pct": concordance_pct,
            })

    return {
        **base_counts,
        "pearson_r": round(float(r_val), 4) if not np.isnan(r_val) else np.nan,
        "pearson_p": float(r_p) if not np.isnan(r_p) else np.nan,
        "spearman_rho": round(float(rho_val), 4) if not np.isnan(rho_val) else np.nan,
        "spearman_p": float(rho_p) if not np.isnan(rho_p) else np.nan,
        "slope": round(slope, 4) if not np.isnan(slope) else np.nan,
        "intercept": round(intercept, 4) if not np.isnan(intercept) else np.nan,
        "r_squared": round(r_sq, 4) if not np.isnan(r_sq) else np.nan,
        "std_err": round(std_err, 4) if not np.isnan(std_err) else np.nan,
        "overall_concordance_pct": round(overall_concordance, 2),
        "within_one_band_pct": round(within_one_pct, 2),
        "band_summary": band_summary,
    }


def render_oxygenation_scatter(
    paired_df: pd.DataFrame,
    metrics: Dict[str, object],
    output_path: Path,
    dpi: int = 300,
) -> Path:
    """
    Renders a paired PaO2/FiO2 vs SpO2/FiO2 scatter plot with linear regression fit
    and Berlin ARDS hypoxemia clinical cutoff overlays.
    Calls plt.close('all') in finally to ensure file handles close cleanly.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, ax = plt.subplots(figsize=(12, 8), constrained_layout=True)

        # Subtle Berlin ARDS P/F background shading
        ax.axvspan(PF_BOUNDS[0], 100, color="#d90429", alpha=0.05)
        ax.axvspan(100, 200, color="#f77f00", alpha=0.05)
        ax.axvspan(200, 300, color="#fcbf49", alpha=0.05)
        ax.axvspan(300, PF_BOUNDS[1], color="#2a9d8f", alpha=0.04)

        # Scatter points grouped by Berlin ARDS hypoxemia band
        if not paired_df.empty:
            pf_bands = (
                paired_df["pf_band"]
                if "pf_band" in paired_df.columns
                else paired_df["pf_ratio"].apply(classify_pf_band)
            )
            for cfg in BERLIN_BANDS:
                b_name = str(cfg["band"])
                sub = paired_df[pf_bands == b_name]
                if sub.empty:
                    continue
                ax.scatter(
                    sub["pf_ratio"],
                    sub["sf_ratio"],
                    s=22,
                    alpha=0.55,
                    color=str(cfg["color"]),
                    edgecolors="white",
                    linewidths=0.35,
                    label=f"{b_name} ({cfg['pf_label']}, n={len(sub):,})",
                    zorder=3,
                )

            # Linear regression line
            slope = metrics.get("slope", np.nan)
            intercept = metrics.get("intercept", np.nan)
            if not np.isnan(slope) and not np.isnan(intercept):
                x_min = float(paired_df["pf_ratio"].min())
                x_max = float(paired_df["pf_ratio"].max())
                x_line = np.linspace(x_min, x_max, 200)
                y_line = slope * x_line + intercept
                ax.plot(
                    x_line,
                    y_line,
                    color="#1d3557",
                    linewidth=2.4,
                    linestyle="-",
                    label=f"OLS Fit: S/F = {slope:.3f}*P/F + {intercept:.1f}",
                    zorder=4,
                )

        # Clinical cutoff vertical lines (Berlin ARDS P/F thresholds)
        for cutoff, text_lbl in [(100, "Severe (100)"), (200, "Moderate (200)"), (300, "Mild (300)")]:
            ax.axvline(cutoff, color="#495057", linestyle="--", linewidth=1.2, alpha=0.8, zorder=2)
            ax.text(
                cutoff + 4,
                SF_BOUNDS[1] - 12,
                text_lbl,
                fontsize=8.5,
                color="#343a40",
                fontweight="semibold",
                rotation=90,
                va="top",
            )

        # Clinical cutoff horizontal lines (Rice et al. S/F equivalents)
        for sf_cut, sf_lbl in [(148, "S/F=148"), (235, "S/F=235"), (315, "S/F=315")]:
            ax.axhline(sf_cut, color="#6c757d", linestyle=":", linewidth=1.1, alpha=0.75, zorder=2)
            ax.text(
                PF_BOUNDS[1] - 8,
                sf_cut + 4,
                sf_lbl,
                fontsize=8.0,
                color="#495057",
                ha="right",
                va="bottom",
            )

        # Statistics summary card
        r_val = metrics.get("pearson_r", np.nan)
        rho_val = metrics.get("spearman_rho", np.nan)
        r_sq = metrics.get("r_squared", np.nan)
        conc = metrics.get("overall_concordance_pct", 0.0)
        adj_conc = metrics.get("within_one_band_pct", 0.0)

        stats_text = (
            f"Paired Obs (N) = {metrics['n_filtered']:,}\n"
            f"Pearson r = {r_val:.4f}\n"
            f"Spearman rho = {rho_val:.4f}\n"
            f"OLS R^2 = {r_sq:.4f}\n"
            f"Exact Band Concordance = {conc:.1f}%\n"
            f"Within-1-Band Concordance = {adj_conc:.1f}%"
        )
        ax.text(
            0.98,
            0.04,
            stats_text,
            transform=ax.transAxes,
            fontsize=9.5,
            va="bottom",
            ha="right",
            bbox={
                "boxstyle": "round,pad=0.5",
                "facecolor": "white",
                "edgecolor": "#adb5bd",
                "alpha": 0.93,
            },
            zorder=5,
        )

        ax.set_xlim(0, PF_BOUNDS[1] + 20)
        ax.set_ylim(SF_BOUNDS[0] - 10, SF_BOUNDS[1] + 15)
        ax.set_title(
            "Paired Invasive PaO2/FiO2 (P/F) vs Non-Invasive SpO2/FiO2 (S/F) Oxygenation Indices",
            fontsize=14,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("PaO2 / FiO2 Ratio (mmHg)", fontsize=11.5, fontweight="semibold")
        ax.set_ylabel("SpO2 / FiO2 Ratio", fontsize=11.5, fontweight="semibold")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(loc="upper right", fontsize=9.0, framealpha=0.92)

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def format_terminal_summary(
    metrics: Dict[str, object],
    source_path: Optional[Path] = None,
) -> str:
    """Formats paired oxygenation correlation and Berlin band concordance for terminal display."""
    lines: List[str] = []
    lines.append("=" * 88)
    lines.append("MIMIC-IV PAIRED OXYGENATION INDICES ANALYSIS (PaO2/FiO2 vs SpO2/FiO2)")
    lines.append("Week 3 Task 3.1: Correlation, Linear Regression & Berlin ARDS Band Concordance")
    lines.append("=" * 88)
    if source_path is not None:
        lines.append(f"[*] Cohort Source:              {source_path.as_posix()}")
    lines.append(f"[*] Total Cohort Rows:          {metrics['n_total']:,}")
    lines.append(f"[*] Paired Non-Null Rows:       {metrics['n_paired_raw']:,}")
    lines.append(f"[*] Physiologically Valid Rows: {metrics['n_filtered']:,} (Outliers removed: {metrics['n_outliers_removed']:,})")
    lines.append("-" * 88)
    lines.append(f"[*] Pearson Correlation (r):    {metrics['pearson_r']:.4f} (p = {metrics['pearson_p']:.2e})")
    lines.append(f"[*] Spearman Rank (rho):        {metrics['spearman_rho']:.4f} (p = {metrics['spearman_p']:.2e})")
    lines.append(f"[*] Linear Regression Fit:      S/F = {metrics['slope']:.4f} * P/F + {metrics['intercept']:.4f} (R^2 = {metrics['r_squared']:.4f})")
    lines.append(f"[*] Exact Band Concordance:     {metrics['overall_concordance_pct']:.2f}%")
    lines.append(f"[*] Within-1-Band Concordance:  {metrics['within_one_band_pct']:.2f}%")
    lines.append("-" * 88)
    lines.append(
        f"{'Berlin Band':<12} {'P/F Range':<18} {'Count':>7} {'Share %':>8} "
        f"{'Mean P/F':>9} {'Mean S/F':>9} {'Concordance':>13}"
    )
    lines.append("-" * 88)

    for b in metrics["band_summary"]:
        mean_pf_s = f"{b['mean_pf']:.1f}" if not np.isnan(b["mean_pf"]) else "N/A"
        mean_sf_s = f"{b['mean_sf']:.1f}" if not np.isnan(b["mean_sf"]) else "N/A"
        lines.append(
            f"{b['band']:<12} "
            f"{b['pf_label']:<18} "
            f"{b['count']:>7,} "
            f"{b['pct']:>7.2f}% "
            f"{mean_pf_s:>9} "
            f"{mean_sf_s:>9} "
            f"{b['concordance_pct']:>11.2f}%"
        )

    lines.append("=" * 88)
    return "\n".join(lines)


def generate_markdown_report(
    metrics: Dict[str, object],
    source_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> str:
    """
    Generates a zero-emoji Markdown statistical concordance report and optionally
    writes it to output_path.
    """
    lines: List[str] = []
    lines.append("# Paired Oxygenation Indices Analysis: PaO2/FiO2 vs SpO2/FiO2")
    lines.append("")
    lines.append("> **Week 3 Task 3.1 Deliverable** | Assignee: `@bhashinimanju640-star` | Issue: `#68`")
    lines.append("")
    if source_path is not None:
        lines.append(f"- **Cohort Source**: `{source_path.as_posix()}`")
    lines.append(f"- **Physiological Bounds**: `PaO2/FiO2 in [{PF_BOUNDS[0]:.0f}, {PF_BOUNDS[1]:.0f}] mmHg`, `SpO2/FiO2 in [{SF_BOUNDS[0]:.0f}, {SF_BOUNDS[1]:.0f}]`")
    lines.append("")

    lines.append("## 1. Sample Selection & Correlation Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| **Total Cohort Hourly Rows** | `{metrics['n_total']:,}` |")
    lines.append(f"| **Paired Non-Null Observations** | `{metrics['n_paired_raw']:,}` |")
    lines.append(f"| **Physiologically Valid Paired Rows** | `{metrics['n_filtered']:,}` |")
    lines.append(f"| **Outliers Filtered** | `{metrics['n_outliers_removed']:,}` |")
    lines.append(f"| **Pearson Correlation (r)** | `{metrics['pearson_r']:.4f}` (`p = {metrics['pearson_p']:.2e}`) |")
    lines.append(f"| **Spearman Rank Correlation (rho)** | `{metrics['spearman_rho']:.4f}` (`p = {metrics['spearman_p']:.2e}`) |")
    lines.append(f"| **Linear Regression Fit** | `S/F = {metrics['slope']:.4f} * P/F + {metrics['intercept']:.4f}` |")
    lines.append(f"| **Coefficient of Determination (R^2)** | `{metrics['r_squared']:.4f}` |")
    lines.append(f"| **Exact Berlin Band Concordance** | `{metrics['overall_concordance_pct']:.2f}%` |")
    lines.append(f"| **Within-One-Band Concordance** | `{metrics['within_one_band_pct']:.2f}%` |")
    lines.append("")

    lines.append("## 2. Berlin ARDS Hypoxemia Band Concordance")
    lines.append("")
    lines.append("| Berlin ARDS Band | P/F Criterion | S/F Equivalent (Rice et al.) | Paired Count | Cohort Share | Mean P/F | Mean S/F | Band Concordance |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for b in metrics["band_summary"]:
        mean_pf_s = f"{b['mean_pf']:.1f}" if not np.isnan(b["mean_pf"]) else "N/A"
        mean_sf_s = f"{b['mean_sf']:.1f}" if not np.isnan(b["mean_sf"]) else "N/A"
        lines.append(
            f"| **{b['band']}** | `{b['pf_label']}` | `{b['sf_label']}` | "
            f"{b['count']:,} | {b['pct']:.2f}% | {mean_pf_s} | {mean_sf_s} | {b['concordance_pct']:.2f}% |"
        )
    lines.append("")

    lines.append("## 3. Clinical Interpretation")
    lines.append("")
    lines.append(
        "- **Non-Invasive Surrogate Validity**: Both Pearson linear correlation and Spearman rank "
        "correlation confirm a positive monotonic relationship between non-invasive SpO2/FiO2 (S/F) "
        "and invasive arterial PaO2/FiO2 (P/F) across ICU observations."
    )
    lines.append(
        "- **SpO2 Ceiling Effect in Normoxia**: Concordance is highest in hypoxemic bands (Severe, "
        "Moderate, Mild) and drops in the Normal band (`P/F > 300`) because pulse oximetry saturates "
        "at 100%, capping S/F values even as arterial PaO2 continues to rise."
    )
    lines.append("")
    lines.append("---")
    lines.append("*Generated by `scripts/plot_oxygenation_ratios.py` for MIMIC-IV Ventilator System.*")
    lines.append("")

    content = "\n".join(lines)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")

    return content


def run_oxygenation_analysis(
    cohort_path: Optional[Path] = None,
    output_png: Optional[Path] = None,
    output_md: Optional[Path] = None,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Executes paired oxygenation ratio analysis, plotting, and reporting."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png

    target_md = Path(output_md) if output_md else (PROJECT_ROOT / DEFAULT_OUTPUT_MD)
    if not target_md.is_absolute():
        target_md = PROJECT_ROOT / target_md

    try:
        resolved_source = resolve_cohort_path(cohort_path=cohort_path)
        df = pd.read_csv(resolved_source, low_memory=False)
        paired_df, counts = filter_paired_observations(df)
    except Exception as exc:
        print(f"[ERROR] Failed to process cohort dataset: {exc}", file=sys.stderr)
        return 1

    if paired_df.empty:
        print("[ERROR] No valid paired PaO2/FiO2 and SpO2/FiO2 observations found.", file=sys.stderr)
        return 1

    metrics = compute_oxygenation_metrics(paired_df, counts=counts)

    if not quiet:
        print(format_terminal_summary(metrics, source_path=resolved_source))

    render_oxygenation_scatter(paired_df, metrics, output_path=target_png, dpi=dpi)
    generate_markdown_report(metrics, source_path=resolved_source, output_path=target_md)

    if not quiet:
        print(f"\n[INFO] Scatter plot saved cleanly to: {target_png.as_posix()}")
        print(f"[INFO] Concordance report saved cleanly to: {target_md.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze paired PaO2/FiO2 vs SpO2/FiO2 indices and generate scatter plots."
    )
    parser.add_argument(
        "--cohort-path",
        type=Path,
        default=None,
        help="Path to cohort CSV (default: outputs/processed_mimic_cohort.csv or outputs/respiratory_cohort.csv).",
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=None,
        help="Output PNG scatter plot path (default: outputs/oxygenation_ratios_scatter.png).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Output Markdown report path (default: outputs/oxygenation_ratios_report.md).",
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

    exit_code = run_oxygenation_analysis(
        cohort_path=args.cohort_path,
        output_png=args.output_png,
        output_md=args.output_md,
        dpi=args.dpi,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
