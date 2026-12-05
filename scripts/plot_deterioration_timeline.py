"""
Deterioration Event Frequency & ICU Admission Timeline Analysis.

Quantifies acute respiratory deterioration onset timing relative to ICU admission
hours across the MIMIC-IV cohort:
- Hourly instant_deterioration and target_deterioration_lead rates (0-72h)
- Time-bucketed event rates (0-12h, 12-24h, 24-48h, 48-72h, >72h)
- Peak deterioration window and median time-to-first-onset per ICU stay
- Kaplan-Meier-style cumulative event-onset progression curve

Outputs:
- outputs/deterioration_timeline.png
- outputs/deterioration_timeline_report.md

Assigned for Week 3 Task 3.5 (Issue #72).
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_COHORT_CANDIDATES = [
    Path("outputs") / "processed_mimic_cohort.csv",
    Path("outputs") / "respiratory_cohort.csv",
]
DEFAULT_OUTPUT_PNG = Path("outputs") / "deterioration_timeline.png"
DEFAULT_OUTPUT_MD = Path("outputs") / "deterioration_timeline_report.md"

MAX_TIMELINE_HOUR = 72

TIME_BUCKET_ORDER = ["0-12h", "12-24h", "24-48h", "48-72h", ">72h"]
TIME_BUCKET_BOUNDS: List[Tuple[str, float, float]] = [
    ("0-12h", 0.0, 12.0),
    ("12-24h", 12.0, 24.0),
    ("24-48h", 24.0, 48.0),
    ("48-72h", 48.0, 72.0),
    (">72h", 72.0, float("inf")),
]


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


def assign_timeline_buckets(hours: pd.Series) -> pd.Series:
    """
    Assigns numeric hour_from_intime values into ordered ICU admission intervals:
    0-12h, 12-24h, 24-48h, 48-72h, >72h.
    """
    numeric_hours = pd.to_numeric(hours, errors="coerce")
    buckets = pd.Series(pd.NA, index=hours.index, dtype="object")

    for label, low, high in TIME_BUCKET_BOUNDS:
        if np.isinf(high):
            mask = numeric_hours >= low
        else:
            mask = (numeric_hours >= low) & (numeric_hours < high)
        buckets.loc[mask] = label

    return pd.Series(
        pd.Categorical(buckets, categories=TIME_BUCKET_ORDER, ordered=True),
        index=hours.index,
    )


def compute_hourly_rates(
    df: pd.DataFrame,
    max_hour: int = MAX_TIMELINE_HOUR,
) -> pd.DataFrame:
    """Computes instant and lead deterioration event rates for each hour 0..max_hour."""
    work_df = df.copy()
    work_df["hour_int"] = pd.to_numeric(work_df["hour_from_intime"], errors="coerce")
    work_df = work_df.dropna(subset=["hour_int"])
    work_df["hour_int"] = work_df["hour_int"].astype(int)
    work_df = work_df[(work_df["hour_int"] >= 0) & (work_df["hour_int"] <= max_hour)]

    rows: List[Dict[str, object]] = []
    for hr in range(max_hour + 1):
        sub = work_df[work_df["hour_int"] == hr]
        n_obs = int(len(sub))
        if n_obs == 0:
            rows.append({
                "hour": hr,
                "n_obs": 0,
                "instant_events": 0,
                "instant_rate_pct": 0.0,
                "lead_events": 0,
                "lead_rate_pct": 0.0,
            })
        else:
            inst_cnt = int(pd.to_numeric(sub["instant_deterioration"], errors="coerce").fillna(0).sum())
            lead_cnt = int(pd.to_numeric(sub["target_deterioration_lead"], errors="coerce").fillna(0).sum())
            rows.append({
                "hour": hr,
                "n_obs": n_obs,
                "instant_events": inst_cnt,
                "instant_rate_pct": round(inst_cnt / n_obs * 100.0, 2),
                "lead_events": lead_cnt,
                "lead_rate_pct": round(lead_cnt / n_obs * 100.0, 2),
            })

    return pd.DataFrame(rows)


def compute_bucket_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates instant and lead deterioration event rates across ICU admission intervals."""
    work_df = df.copy()
    work_df["timeline_bucket"] = assign_timeline_buckets(work_df["hour_from_intime"])

    rows: List[Dict[str, object]] = []
    for bucket in TIME_BUCKET_ORDER:
        sub = work_df[work_df["timeline_bucket"] == bucket]
        n_obs = int(len(sub))
        n_stays = int(sub["stay_id"].nunique()) if "stay_id" in sub.columns and n_obs > 0 else 0

        if n_obs == 0:
            rows.append({
                "bucket": bucket,
                "n_obs": 0,
                "n_stays": 0,
                "instant_events": 0,
                "instant_rate_pct": 0.0,
                "lead_events": 0,
                "lead_rate_pct": 0.0,
            })
        else:
            inst_cnt = int(pd.to_numeric(sub["instant_deterioration"], errors="coerce").fillna(0).sum())
            lead_cnt = int(pd.to_numeric(sub["target_deterioration_lead"], errors="coerce").fillna(0).sum())
            rows.append({
                "bucket": bucket,
                "n_obs": n_obs,
                "n_stays": n_stays,
                "instant_events": inst_cnt,
                "instant_rate_pct": round(inst_cnt / n_obs * 100.0, 2),
                "lead_events": lead_cnt,
                "lead_rate_pct": round(lead_cnt / n_obs * 100.0, 2),
            })

    return pd.DataFrame(rows)


def compute_stay_onset_and_km(
    df: pd.DataFrame,
    max_hour: int = MAX_TIMELINE_HOUR,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """
    Computes per-stay first instant deterioration onset timing and a
    Kaplan-Meier-style cumulative event-onset progression curve across 0..max_hour.
    """
    if df.empty or "stay_id" not in df.columns:
        empty_km = pd.DataFrame({
            "hour": list(range(max_hour + 1)),
            "n_at_risk": [0] * (max_hour + 1),
            "new_onsets": [0] * (max_hour + 1),
            "km_survival": [1.0] * (max_hour + 1),
            "km_cumulative_onset_pct": [0.0] * (max_hour + 1),
        })
        return {
            "total_stays": 0,
            "stays_with_onset": 0,
            "stays_with_onset_pct": 0.0,
            "median_onset_hours": np.nan,
            "q25_onset_hours": np.nan,
            "q75_onset_hours": np.nan,
            "mean_onset_hours": np.nan,
        }, empty_km

    work_df = df.copy()
    work_df["hour_num"] = pd.to_numeric(work_df["hour_from_intime"], errors="coerce")
    work_df["inst_flag"] = pd.to_numeric(work_df["instant_deterioration"], errors="coerce").fillna(0)
    work_df = work_df.dropna(subset=["hour_num"])

    stay_followup = work_df.groupby("stay_id")["hour_num"].max()
    pos_df = work_df[work_df["inst_flag"] == 1]
    first_onset = pos_df.groupby("stay_id")["hour_num"].min()

    total_stays = int(len(stay_followup))
    stays_with_onset = int(len(first_onset))
    stays_pct = round(stays_with_onset / total_stays * 100.0, 2) if total_stays > 0 else 0.0

    if stays_with_onset > 0:
        median_onset = round(float(first_onset.median()), 2)
        q25_onset = round(float(first_onset.quantile(0.25)), 2)
        q75_onset = round(float(first_onset.quantile(0.75)), 2)
        mean_onset = round(float(first_onset.mean()), 2)
    else:
        median_onset = q25_onset = q75_onset = mean_onset = np.nan

    km_rows: List[Dict[str, object]] = []
    survival = 1.0

    for hr in range(max_hour + 1):
        at_risk_mask = (stay_followup >= hr) & (~stay_followup.index.isin(first_onset[first_onset < hr].index))
        n_at_risk = int(at_risk_mask.sum())
        new_onsets = int(((first_onset >= hr) & (first_onset < hr + 1)).sum())

        if n_at_risk > 0 and new_onsets > 0:
            survival = survival * (1.0 - min(new_onsets / n_at_risk, 1.0))

        cum_onset_pct = round((1.0 - survival) * 100.0, 2)
        km_rows.append({
            "hour": hr,
            "n_at_risk": n_at_risk,
            "new_onsets": new_onsets,
            "km_survival": round(survival, 6),
            "km_cumulative_onset_pct": cum_onset_pct,
        })

    onset_summary = {
        "total_stays": total_stays,
        "stays_with_onset": stays_with_onset,
        "stays_with_onset_pct": stays_pct,
        "median_onset_hours": median_onset,
        "q25_onset_hours": q25_onset,
        "q75_onset_hours": q75_onset,
        "mean_onset_hours": mean_onset,
    }
    return onset_summary, pd.DataFrame(km_rows)


def identify_peak_windows(
    hourly_df: pd.DataFrame,
    bucket_df: pd.DataFrame,
) -> Dict[str, object]:
    """Identifies the peak deterioration interval and peak individual hour."""
    non_empty_buckets = bucket_df[bucket_df["n_obs"] > 0]
    if non_empty_buckets.empty:
        peak_bucket = "N/A"
        peak_bucket_rate = 0.0
    else:
        idx_b = non_empty_buckets["instant_rate_pct"].idxmax()
        peak_bucket = str(non_empty_buckets.loc[idx_b, "bucket"])
        peak_bucket_rate = float(non_empty_buckets.loc[idx_b, "instant_rate_pct"])

    non_empty_hours = hourly_df[hourly_df["n_obs"] > 0]
    if non_empty_hours.empty:
        peak_hour = -1
        peak_hour_rate = 0.0
    else:
        idx_h = non_empty_hours["instant_rate_pct"].idxmax()
        peak_hour = int(non_empty_hours.loc[idx_h, "hour"])
        peak_hour_rate = float(non_empty_hours.loc[idx_h, "instant_rate_pct"])

    return {
        "peak_bucket": peak_bucket,
        "peak_bucket_rate_pct": round(peak_bucket_rate, 2),
        "peak_hour": peak_hour,
        "peak_hour_rate_pct": round(peak_hour_rate, 2),
    }


def render_deterioration_timeline(
    hourly_df: pd.DataFrame,
    bucket_df: pd.DataFrame,
    km_df: pd.DataFrame,
    onset_summary: Dict[str, object],
    peak_info: Dict[str, object],
    output_path: Path,
    dpi: int = 300,
) -> Path:
    """
    Renders a 2-panel timeline figure:
    1) Hourly deterioration event rate (0-72h) for instant and lead labels
    2) Kaplan-Meier-style cumulative stay event-onset curve (0-72h)
    Calls plt.close('all') in finally to release file handles cleanly.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True, constrained_layout=True)
        fig.suptitle(
            "MIMIC-IV ICU Admission Deterioration Timeline & Cumulative Onset Progression (0-72h)",
            fontsize=15,
            fontweight="bold",
        )

        hours = hourly_df["hour"].values
        inst_rate = hourly_df["instant_rate_pct"].values
        lead_rate = hourly_df["lead_rate_pct"].values

        ax1.plot(
            hours,
            inst_rate,
            color="#d90429",
            linewidth=2.0,
            marker="o",
            markersize=3.5,
            label="Instant Deterioration Rate (%)",
            zorder=3,
        )
        ax1.plot(
            hours,
            lead_rate,
            color="#457b9d",
            linewidth=1.8,
            linestyle="--",
            marker="s",
            markersize=3.0,
            label="Forward Lead Target Rate (%)",
            zorder=3,
        )

        peak_b = str(peak_info.get("peak_bucket", ""))
        for b_label, b_low, b_high in TIME_BUCKET_BOUNDS:
            if b_label == peak_b and not np.isinf(b_high):
                ax1.axvspan(
                    b_low,
                    b_high,
                    color="#d90429",
                    alpha=0.08,
                    label=f"Peak Window: {b_label} ({peak_info['peak_bucket_rate_pct']:.2f}%)",
                )

        for div in [12, 24, 48, 72]:
            ax1.axvline(div, color="#6c757d", linestyle=":", linewidth=1.1, alpha=0.8)

        ax1.set_title("Hourly Acute Deterioration Event Frequency by ICU Admission Hour", fontsize=12.5, fontweight="bold")
        ax1.set_ylabel("Event Rate (%)", fontsize=11, fontweight="semibold")
        ax1.grid(True, linestyle="--", alpha=0.45)
        ax1.legend(loc="upper right", fontsize=9.0, framealpha=0.92)

        km_hours = km_df["hour"].values
        km_cum = km_df["km_cumulative_onset_pct"].values

        ax2.step(
            km_hours,
            km_cum,
            where="post",
            color="#1d3557",
            linewidth=2.5,
            label="KM Cumulative Event-Onset Progression (%)",
            zorder=3,
        )
        ax2.fill_between(km_hours, km_cum, step="post", color="#1d3557", alpha=0.14, zorder=2)

        med_onset = onset_summary.get("median_onset_hours", np.nan)
        if not np.isnan(med_onset):
            ax2.axvline(
                med_onset,
                color="#e76f51",
                linestyle="--",
                linewidth=1.8,
                label=f"Median First Onset: {med_onset:.1f}h (IQR: {onset_summary['q25_onset_hours']:.1f}-{onset_summary['q75_onset_hours']:.1f}h)",
                zorder=4,
            )

        for div in [12, 24, 48, 72]:
            ax2.axvline(div, color="#6c757d", linestyle=":", linewidth=1.1, alpha=0.8)

        stats_box = (
            f"Total ICU Stays = {onset_summary['total_stays']:,}\n"
            f"Stays with Onset = {onset_summary['stays_with_onset']:,} ({onset_summary['stays_with_onset_pct']:.1f}%)\n"
            f"72h KM Cumulative Onset = {km_cum[-1] if len(km_cum) > 0 else 0.0:.1f}%\n"
            f"Peak Hour = {peak_info['peak_hour']}h ({peak_info['peak_hour_rate_pct']:.1f}%)"
        )
        ax2.text(
            0.98,
            0.06,
            stats_box,
            transform=ax2.transAxes,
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

        ax2.set_title("Kaplan-Meier Cumulative First Deterioration Onset Progression", fontsize=12.5, fontweight="bold")
        ax2.set_xlabel("Hours From ICU Admission (hour_from_intime)", fontsize=11, fontweight="semibold")
        ax2.set_ylabel("Cumulative Onset (%)", fontsize=11, fontweight="semibold")
        ax2.set_xlim(0, MAX_TIMELINE_HOUR)
        ax2.set_xticks([0, 12, 24, 36, 48, 60, 72])
        ax2.set_ylim(0, max(60.0, float(np.max(km_cum)) * 1.15 if len(km_cum) > 0 else 60.0))
        ax2.grid(True, linestyle="--", alpha=0.45)
        ax2.legend(loc="upper left", fontsize=9.0, framealpha=0.92)

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def format_terminal_summary(
    bucket_df: pd.DataFrame,
    onset_summary: Dict[str, object],
    peak_info: Dict[str, object],
    km_df: pd.DataFrame,
    source_path: Optional[Path] = None,
) -> str:
    """Formats deterioration timeline breakdown for terminal stdout."""
    lines: List[str] = []
    lines.append("=" * 88)
    lines.append("MIMIC-IV DETERIORATION EVENT TIMELINE & ONSET PROGRESSION SUMMARY")
    lines.append("Week 3 Task 3.5: ICU Admission Hour Stratification & Kaplan-Meier Onset Analysis")
    lines.append("=" * 88)
    if source_path is not None:
        lines.append(f"[*] Cohort Source:              {source_path.as_posix()}")
    lines.append(f"[*] Total ICU Stays:            {onset_summary['total_stays']:,}")
    lines.append(f"[*] Stays with Deterioration:   {onset_summary['stays_with_onset']:,} ({onset_summary['stays_with_onset_pct']:.2f}%)")
    med_s = f"{onset_summary['median_onset_hours']:.2f}h" if not np.isnan(onset_summary["median_onset_hours"]) else "N/A"
    iqr_s = (
        f"({onset_summary['q25_onset_hours']:.1f}h - {onset_summary['q75_onset_hours']:.1f}h)"
        if not np.isnan(onset_summary["q25_onset_hours"])
        else ""
    )
    lines.append(f"[*] Median Time to First Onset: {med_s} {iqr_s}")
    lines.append(f"[*] Peak Deterioration Window:  {peak_info['peak_bucket']} ({peak_info['peak_bucket_rate_pct']:.2f}% instant rate)")
    lines.append(f"[*] Peak Single Hour (0-72h):   Hour {peak_info['peak_hour']} ({peak_info['peak_hour_rate_pct']:.2f}% instant rate)")
    lines.append("-" * 88)
    lines.append(
        f"{'Time Bucket':<12} {'Hourly Obs':>11} {'Stays':>8} "
        f"{'Instant Evt':>12} {'Instant %':>10} {'Lead Evt':>10} {'Lead %':>9}"
    )
    lines.append("-" * 88)

    for _, row in bucket_df.iterrows():
        lines.append(
            f"{str(row['bucket']):<12} "
            f"{int(row['n_obs']):>11,} "
            f"{int(row['n_stays']):>8,} "
            f"{int(row['instant_events']):>12,} "
            f"{float(row['instant_rate_pct']):>9.2f}% "
            f"{int(row['lead_events']):>10,} "
            f"{float(row['lead_rate_pct']):>8.2f}%"
        )

    lines.append("-" * 88)
    lines.append("KAPLAN-MEIER CUMULATIVE EVENT-ONSET MILESTONES:")
    for milestone_hr in [0, 12, 24, 48, 72]:
        m_row = km_df[km_df["hour"] == milestone_hr]
        if not m_row.empty:
            r = m_row.iloc[0]
            lines.append(
                f"  Hour {milestone_hr:>2}h | At-Risk Stays: {int(r['n_at_risk']):>3} | "
                f"KM Cumulative Onset: {float(r['km_cumulative_onset_pct']):>6.2f}%"
            )
    lines.append("=" * 88)
    return "\n".join(lines)


def generate_markdown_report(
    bucket_df: pd.DataFrame,
    onset_summary: Dict[str, object],
    peak_info: Dict[str, object],
    km_df: pd.DataFrame,
    source_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> str:
    """Generates a zero-emoji Markdown temporal breakdown report."""
    lines: List[str] = []
    lines.append("# ICU Deterioration Event Timeline & Onset Analysis")
    lines.append("")
    lines.append("> **Week 3 Task 3.5 Deliverable** | Assignee: `@bhashinimanju640-star` | Issue: `#72`")
    lines.append("")
    if source_path is not None:
        lines.append(f"- **Cohort Source**: `{source_path.as_posix()}`")
    lines.append("")

    lines.append("## 1. Deterioration Onset & Peak Window Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| **Total Evaluated ICU Stays** | `{onset_summary['total_stays']:,}` |")
    lines.append(f"| **Stays Experiencing Instant Deterioration** | `{onset_summary['stays_with_onset']:,}` (`{onset_summary['stays_with_onset_pct']:.2f}%`) |")
    med_s = f"`{onset_summary['median_onset_hours']:.2f} hours`" if not np.isnan(onset_summary["median_onset_hours"]) else "`N/A`"
    lines.append(f"| **Median Hours to First Onset** | {med_s} |")
    if not np.isnan(onset_summary["q25_onset_hours"]):
        lines.append(f"| **First Onset IQR (Q1 - Q3)** | `{onset_summary['q25_onset_hours']:.2f} - {onset_summary['q75_onset_hours']:.2f} hours` |")
    lines.append(f"| **Peak Deterioration Window** | `{peak_info['peak_bucket']}` (`{peak_info['peak_bucket_rate_pct']:.2f}%` instant rate) |")
    lines.append(f"| **Peak Single Hour (0-72h)** | `Hour {peak_info['peak_hour']}` (`{peak_info['peak_hour_rate_pct']:.2f}%` instant rate) |")
    lines.append("")

    lines.append("## 2. Deterioration Event Rates by ICU Admission Interval")
    lines.append("")
    lines.append("| ICU Admission Interval | Hourly Rows | Distinct Stays | Instant Events | Instant Rate | Lead Target Events | Lead Target Rate |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, row in bucket_df.iterrows():
        lines.append(
            f"| **{row['bucket']}** | {int(row['n_obs']):,} | {int(row['n_stays']):,} | "
            f"{int(row['instant_events']):,} | {float(row['instant_rate_pct']):.2f}% | "
            f"{int(row['lead_events']):,} | {float(row['lead_rate_pct']):.2f}% |"
        )
    lines.append("")

    lines.append("## 3. Kaplan-Meier Cumulative Event-Onset Progression")
    lines.append("")
    lines.append("| ICU Hour | Stays at Risk | KM Survival S(t) | KM Cumulative Onset 1 - S(t) |")
    lines.append("| :---: | :---: | :---: | :---: |")
    for milestone_hr in [0, 12, 24, 48, 72]:
        m_row = km_df[km_df["hour"] == milestone_hr]
        if not m_row.empty:
            r = m_row.iloc[0]
            lines.append(
                f"| **{milestone_hr}h** | {int(r['n_at_risk']):,} | "
                f"{float(r['km_survival']):.4f} | {float(r['km_cumulative_onset_pct']):.2f}% |"
            )
    lines.append("")
    lines.append("---")
    lines.append("*Generated by `scripts/plot_deterioration_timeline.py` for MIMIC-IV Ventilator System.*")
    lines.append("")

    content = "\n".join(lines)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")

    return content


def run_deterioration_timeline(
    cohort_path: Optional[Path] = None,
    output_png: Optional[Path] = None,
    output_md: Optional[Path] = None,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Executes deterioration timeline analysis, plotting, and markdown reporting."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png

    target_md = Path(output_md) if output_md else (PROJECT_ROOT / DEFAULT_OUTPUT_MD)
    if not target_md.is_absolute():
        target_md = PROJECT_ROOT / target_md

    try:
        resolved_source = resolve_cohort_path(cohort_path=cohort_path)
        df = pd.read_csv(resolved_source, low_memory=False)
        for col in ["hour_from_intime", "stay_id", "instant_deterioration", "target_deterioration_lead"]:
            if col not in df.columns:
                raise ValueError(f"Required column '{col}' missing from {resolved_source}")
    except Exception as exc:
        print(f"[ERROR] Failed to load cohort dataset: {exc}", file=sys.stderr)
        return 1

    if df.empty:
        print(f"[ERROR] Cohort dataset is empty: {resolved_source}", file=sys.stderr)
        return 1

    hourly_df = compute_hourly_rates(df)
    bucket_df = compute_bucket_rates(df)
    onset_summary, km_df = compute_stay_onset_and_km(df)
    peak_info = identify_peak_windows(hourly_df, bucket_df)

    if not quiet:
        print(format_terminal_summary(bucket_df, onset_summary, peak_info, km_df, source_path=resolved_source))

    render_deterioration_timeline(
        hourly_df,
        bucket_df,
        km_df,
        onset_summary,
        peak_info,
        output_path=target_png,
        dpi=dpi,
    )
    generate_markdown_report(
        bucket_df,
        onset_summary,
        peak_info,
        km_df,
        source_path=resolved_source,
        output_path=target_md,
    )

    if not quiet:
        print(f"\n[INFO] Timeline plot saved cleanly to: {target_png.as_posix()}")
        print(f"[INFO] Timeline report saved cleanly to: {target_md.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze ICU deterioration event frequency and onset timing by admission hour."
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
        help="Output PNG path (default: outputs/deterioration_timeline.png).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Output Markdown report path (default: outputs/deterioration_timeline_report.md).",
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

    exit_code = run_deterioration_timeline(
        cohort_path=args.cohort_path,
        output_png=args.output_png,
        output_md=args.output_md,
        dpi=args.dpi,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

