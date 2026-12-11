"""
Early Warning Lead Time Distribution Analysis.

Computes per-stay and aggregate early warning lead-time statistics (hours before
clinical deterioration onset) strictly for true-positive ICU stay predictions
using 5-fold patient-level GroupKFold out-of-fold (OOF) evaluations across
baseline and gradient-boosting models.

Generates:
- High-resolution distribution and boxplot PNG at outputs/lead_time_distribution.png
  (closing figures cleanly via plt.close('all'))
- Structured JSON summary at outputs/lead_time_summary.json
- Zero-emoji Markdown report at outputs/lead_time_report.md

Assigned for Week 7 Task 7.1 (Issue #172).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import (
    LightGBMEstimatorWrapper,
    RespiratoryPredictorSuite,
    TrainingConfig,
    XGBoostEstimatorWrapper,
    build_logistic_baseline,
    build_random_forest_baseline,
    evaluate_model_groupkfold,
)

DEFAULT_COHORT_CANDIDATES = [
    Path("outputs") / "respiratory_cohort.csv",
    Path("outputs") / "processed_mimic_cohort.csv",
]
DEFAULT_OUTPUT_PNG = Path("outputs") / "lead_time_distribution.png"
DEFAULT_OUTPUT_JSON = Path("outputs") / "lead_time_summary.json"
DEFAULT_OUTPUT_MD = Path("outputs") / "lead_time_report.md"

MODEL_COLORS = {
    "Logistic Regression (L2)": "#1d3557",
    "Random Forest": "#2a9d8f",
    "LightGBM": "#e76f51",
    "XGBoost": "#d90429",
}

STAY_LEAD_COLUMNS = [
    "stay_id",
    "onset_hour",
    "first_alert_hour",
    "lead_time_hours",
    "tp_alert_count",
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


def compute_stay_lead_times(
    df: pd.DataFrame,
    y_prob: Sequence[float],
    threshold: float = 0.5,
    stay_col: str = "stay_id",
    time_col: str = "hour_from_intime",
    onset_col: str = "instant_deterioration",
    target_col: str = "target_deterioration_lead",
) -> Tuple[pd.DataFrame, int]:
    """
    Computes per-stay early warning lead time (hours before clinical deterioration
    onset) strictly for true-positive alerts occurring before deterioration onset.

    Returns:
        (stay_lead_times_df, total_deteriorating_stays)
    """
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")

    if df.empty:
        return pd.DataFrame(columns=STAY_LEAD_COLUMNS), 0

    probs = np.asarray(y_prob, dtype=float).ravel()
    if len(probs) != len(df):
        raise ValueError(
            f"Length mismatch between df ({len(df)}) and y_prob ({len(probs)})"
        )

    for required in (stay_col, time_col, target_col):
        if required not in df.columns:
            raise KeyError(f"Missing required column: {required}")

    work = df[[stay_col, time_col, target_col]].copy()
    if onset_col in df.columns:
        work[onset_col] = pd.to_numeric(df[onset_col], errors="coerce").fillna(0).astype(int)
    else:
        work[onset_col] = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int)

    work[time_col] = pd.to_numeric(work[time_col], errors="coerce")
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce").fillna(0).astype(int)
    work["_prob"] = probs

    onset_mask = work[onset_col] == 1
    if not onset_mask.any():
        return pd.DataFrame(columns=STAY_LEAD_COLUMNS), 0

    if onset_col in df.columns:
        onset_by_stay = work.loc[onset_mask].groupby(stay_col)[time_col].min()
    else:
        onset_by_stay = work.loc[onset_mask].groupby(stay_col)[time_col].max()

    total_deteriorating_stays = int(len(onset_by_stay))

    tp_mask = (work[target_col] == 1) & (work["_prob"] >= float(threshold))
    tp_rows = work.loc[tp_mask].copy()
    if tp_rows.empty:
        return pd.DataFrame(columns=STAY_LEAD_COLUMNS), total_deteriorating_stays

    tp_rows = tp_rows.merge(
        onset_by_stay.rename("_onset_hour"),
        on=stay_col,
        how="inner",
    )
    tp_before_onset = tp_rows.loc[tp_rows[time_col] < tp_rows["_onset_hour"]]
    if tp_before_onset.empty:
        return pd.DataFrame(columns=STAY_LEAD_COLUMNS), total_deteriorating_stays

    grouped = tp_before_onset.groupby(stay_col, sort=True)
    records: List[Dict[str, Any]] = []
    for stay_id, grp in grouped:
        onset_hr = float(grp["_onset_hour"].iloc[0])
        first_alert_hr = float(grp[time_col].min())
        lead_hr = float(onset_hr - first_alert_hr)
        records.append(
            {
                "stay_id": int(stay_id) if isinstance(stay_id, (int, np.integer)) else str(stay_id),
                "onset_hour": round(onset_hr, 4),
                "first_alert_hour": round(first_alert_hr, 4),
                "lead_time_hours": round(lead_hr, 4),
                "tp_alert_count": int(len(grp)),
            }
        )

    stay_df = pd.DataFrame(records, columns=STAY_LEAD_COLUMNS)
    return stay_df, total_deteriorating_stays


def summarize_lead_times(
    stay_lead_df: pd.DataFrame,
    total_deteriorating_stays: Optional[int] = None,
) -> Dict[str, Any]:
    """Computes aggregate lead-time summary statistics (mean, median, IQR, min, max)."""
    if stay_lead_df.empty or "lead_time_hours" not in stay_lead_df.columns:
        return {
            "n_tp_stays": 0,
            "n_deteriorating_stays": int(total_deteriorating_stays) if total_deteriorating_stays is not None else 0,
            "mean_hours": None,
            "std_hours": None,
            "median_hours": None,
            "q25_hours": None,
            "q75_hours": None,
            "iqr_hours": None,
            "min_hours": None,
            "max_hours": None,
        }

    vals = pd.to_numeric(stay_lead_df["lead_time_hours"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return {
            "n_tp_stays": 0,
            "n_deteriorating_stays": int(total_deteriorating_stays) if total_deteriorating_stays is not None else 0,
            "mean_hours": None,
            "std_hours": None,
            "median_hours": None,
            "q25_hours": None,
            "q75_hours": None,
            "iqr_hours": None,
            "min_hours": None,
            "max_hours": None,
        }

    q25 = float(np.percentile(vals, 25))
    q75 = float(np.percentile(vals, 75))
    std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    return {
        "n_tp_stays": int(len(vals)),
        "n_deteriorating_stays": int(total_deteriorating_stays) if total_deteriorating_stays is not None else int(len(vals)),
        "mean_hours": round(float(np.mean(vals)), 4),
        "std_hours": round(std_val, 4),
        "median_hours": round(float(np.median(vals)), 4),
        "q25_hours": round(q25, 4),
        "q75_hours": round(q75, 4),
        "iqr_hours": round(float(q75 - q25), 4),
        "min_hours": round(float(np.min(vals)), 4),
        "max_hours": round(float(np.max(vals)), 4),
    }


def evaluate_models_lead_times(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    threshold: float = 0.5,
    target_col: str = "target_deterioration_lead",
    group_col: str = "subject_id",
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Runs 5-fold patient-level GroupKFold OOF evaluation across baseline and
    boosting models, then computes per-stay and aggregate lead-time distributions.
    """
    model_factories = {
        "Logistic Regression (L2)": lambda: build_logistic_baseline(random_state=random_state),
        "Random Forest": lambda: build_random_forest_baseline(
            n_estimators=100, max_depth=8, random_state=random_state
        ),
        "LightGBM": lambda: LightGBMEstimatorWrapper(random_state=random_state),
        "XGBoost": lambda: XGBoostEstimatorWrapper(random_state=random_state),
    }

    model_results: Dict[str, Dict[str, Any]] = {}
    total_det_stays = 0

    for model_name, factory in model_factories.items():
        eval_res = evaluate_model_groupkfold(
            df=df,
            feature_cols=feature_cols,
            estimator_factory=factory,
            target_col=target_col,
            group_col=group_col,
            n_splits=n_splits,
            random_state=random_state,
        )
        oof_probs = eval_res["oof_probabilities"]
        stay_df, n_det = compute_stay_lead_times(
            df=df,
            y_prob=oof_probs,
            threshold=threshold,
            target_col=target_col,
        )
        total_det_stays = max(total_det_stays, n_det)
        summary = summarize_lead_times(stay_df, total_deteriorating_stays=n_det)

        model_results[model_name] = {
            "summary": summary,
            "per_stay": stay_df.to_dict(orient="records"),
        }

    metadata = {
        "n_rows": int(len(df)),
        "n_patients": int(df[group_col].nunique()) if group_col in df.columns else 0,
        "n_stays": int(df["stay_id"].nunique()) if "stay_id" in df.columns else 0,
        "n_deteriorating_stays": int(total_det_stays),
        "n_features": int(len(feature_cols)),
        "n_splits": int(n_splits),
        "threshold": float(threshold),
    }
    return model_results, metadata


def render_lead_time_distribution(
    model_results: Mapping[str, Mapping[str, Any]],
    output_path: Path,
    metadata: Optional[Mapping[str, Any]] = None,
    dpi: int = 300,
) -> Path:
    """
    Renders a 2-panel lead-time distribution plot (histogram + per-model boxplot)
    and saves cleanly to output_path, closing all figures via plt.close('all').
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, (ax_hist, ax_box) = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)

        non_empty_models: List[Tuple[str, np.ndarray]] = []
        for model_name, res in model_results.items():
            per_stay = res.get("per_stay", [])
            vals = np.array([float(r["lead_time_hours"]) for r in per_stay], dtype=float)
            if len(vals) > 0:
                non_empty_models.append((model_name, vals))

        if not non_empty_models:
            for ax in (ax_hist, ax_box):
                ax.text(
                    0.5,
                    0.5,
                    "No true-positive alerts recorded\nprior to deterioration onset",
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="#495057",
                    transform=ax.transAxes,
                )
                ax.set_xticks([])
                ax.set_yticks([])
            ax_hist.set_title("Lead-Time Histogram", fontsize=12, fontweight="bold")
            ax_box.set_title("Model Lead-Time Comparison", fontsize=12, fontweight="bold")
        else:
            all_vals = np.concatenate([v for _, v in non_empty_models])
            max_lt = max(float(np.max(all_vals)), 1.0)
            bins = np.linspace(0.0, max_lt + 0.5, min(15, max(5, int(np.ceil(max_lt)) + 2)))

            for model_name, vals in non_empty_models:
                color = MODEL_COLORS.get(model_name, "#457b9d")
                med_val = float(np.median(vals))
                ax_hist.hist(
                    vals,
                    bins=bins,
                    alpha=0.45,
                    color=color,
                    edgecolor="white",
                    linewidth=1.0,
                    label=f"{model_name} (n={len(vals)}, med={med_val:.1f}h)",
                )
                ax_hist.axvline(
                    med_val,
                    color=color,
                    linestyle="--",
                    linewidth=1.8,
                    alpha=0.9,
                )

            ax_hist.set_title("Early Warning Lead-Time Distribution", fontsize=12.5, fontweight="bold")
            ax_hist.set_xlabel("Lead Time Before Deterioration Onset (Hours)", fontsize=10.5, fontweight="semibold")
            ax_hist.set_ylabel("True-Positive ICU Stay Count", fontsize=10.5, fontweight="semibold")
            ax_hist.grid(True, linestyle="--", alpha=0.4)
            ax_hist.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

            labels = [m for m, _ in non_empty_models]
            data_arrays = [v for _, v in non_empty_models]
            bp = ax_box.boxplot(
                data_arrays,
                vert=False,
                patch_artist=True,
                tick_labels=labels,
                widths=0.5,
                medianprops={"color": "#111111", "linewidth": 2.0},
            )
            for patch, model_name in zip(bp["boxes"], labels):
                patch.set_facecolor(MODEL_COLORS.get(model_name, "#457b9d"))
                patch.set_alpha(0.65)

            rng = np.random.default_rng(42)
            for idx, (model_name, vals) in enumerate(non_empty_models, start=1):
                y_jitter = idx + rng.uniform(-0.12, 0.12, size=len(vals))
                ax_box.scatter(
                    vals,
                    y_jitter,
                    color=MODEL_COLORS.get(model_name, "#1d3557"),
                    alpha=0.85,
                    s=28,
                    zorder=5,
                )

            ax_box.set_title("Per-Model Lead-Time Boxplots (Median & IQR)", fontsize=12.5, fontweight="bold")
            ax_box.set_xlabel("Lead Time Before Deterioration Onset (Hours)", fontsize=10.5, fontweight="semibold")
            ax_box.grid(True, axis="x", linestyle="--", alpha=0.4)

        if metadata:
            fig.suptitle(
                f"ICU Deterioration Early Warning Lead-Time Analysis "
                f"(Threshold >= {metadata.get('threshold', 0.5):.2f}, "
                f"5-Fold Patient GroupKFold)",
                fontsize=13.5,
                fontweight="bold",
            )

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def _fmt_stat(val: Optional[float]) -> str:
    return f"{val:.2f}" if val is not None else "N/A"


def export_lead_time_summary(
    model_results: Mapping[str, Mapping[str, Any]],
    metadata: Mapping[str, Any],
    output_json: Path,
    output_md: Path,
) -> Tuple[Path, Path]:
    """Exports structured JSON and zero-emoji Markdown lead-time summaries."""
    output_json = Path(output_json)
    output_md = Path(output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "metadata": dict(metadata),
        "models": dict(model_results),
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Early Warning Lead-Time Distribution Report",
        "",
        f"- **Rows Evaluated**: {metadata.get('n_rows', 0):,}",
        f"- **Patients (GroupKFold)**: {metadata.get('n_patients', 0):,}",
        f"- **Total Stays**: {metadata.get('n_stays', 0):,}",
        f"- **Deteriorating Stays**: {metadata.get('n_deteriorating_stays', 0):,}",
        f"- **Alert Probability Threshold**: {metadata.get('threshold', 0.5):.2f}",
        "",
        "## Model Lead-Time Summary (Hours Before Deterioration Onset)",
        "",
        "| Model | TP Stays | Mean (h) | Median (h) | IQR (h) | Min (h) | Max (h) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name, res in model_results.items():
        s = res["summary"]
        lines.append(
            f"| {model_name} | {s['n_tp_stays']} | "
            f"{_fmt_stat(s['mean_hours'])} | {_fmt_stat(s['median_hours'])} | "
            f"{_fmt_stat(s['iqr_hours'])} | {_fmt_stat(s['min_hours'])} | "
            f"{_fmt_stat(s['max_hours'])} |"
        )
    lines.append("")

    output_md.write_text("\n".join(lines), encoding="utf-8")
    return output_json, output_md


def run_lead_time_analysis(
    cohort_path: Optional[Path] = None,
    output_png: Optional[Path] = None,
    output_json: Optional[Path] = None,
    output_md: Optional[Path] = None,
    threshold: float = 0.5,
    n_splits: int = 5,
    random_state: int = 42,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Executes 5-fold GroupKFold lead-time analysis and exports PNG, JSON, and Markdown."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    target_json = Path(output_json) if output_json else (PROJECT_ROOT / DEFAULT_OUTPUT_JSON)
    target_md = Path(output_md) if output_md else (PROJECT_ROOT / DEFAULT_OUTPUT_MD)
    for p_name, p_val in (("png", target_png), ("json", target_json), ("md", target_md)):
        if not p_val.is_absolute():
            if p_name == "png":
                target_png = PROJECT_ROOT / p_val
            elif p_name == "json":
                target_json = PROJECT_ROOT / p_val
            else:
                target_md = PROJECT_ROOT / p_val

    try:
        resolved_source = resolve_cohort_path(cohort_path=cohort_path)
        df = pd.read_csv(resolved_source, low_memory=False)
        suite = RespiratoryPredictorSuite(
            config=TrainingConfig(
                data_path=str(resolved_source),
                target_column="target_deterioration_lead",
                n_splits=n_splits,
                random_state=random_state,
            )
        )
        prepared_df, feature_cols = suite.prepare_features(df)
        model_results, metadata = evaluate_models_lead_times(
            df=prepared_df,
            feature_cols=feature_cols,
            threshold=threshold,
            target_col="target_deterioration_lead",
            group_col="subject_id",
            n_splits=n_splits,
            random_state=random_state,
        )
    except Exception as exc:
        print(f"[ERROR] Failed to run lead-time analysis: {exc}", file=sys.stderr)
        return 1

    render_lead_time_distribution(
        model_results=model_results,
        output_path=target_png,
        metadata=metadata,
        dpi=dpi,
    )
    export_lead_time_summary(
        model_results=model_results,
        metadata=metadata,
        output_json=target_json,
        output_md=target_md,
    )

    if not quiet:
        print("=" * 88)
        print("MIMIC-IV EARLY WARNING LEAD-TIME DISTRIBUTION ANALYSIS")
        print("=" * 88)
        print(f"[*] Cohort Source: {resolved_source.as_posix()}")
        print(
            f"[*] Scope:         {metadata['n_rows']:,} rows | {metadata['n_patients']:,} patients | "
            f"{metadata['n_stays']:,} stays ({metadata['n_deteriorating_stays']} deteriorating)"
        )
        print(f"[*] Threshold:     {threshold:.2f} | 5-Fold Patient GroupKFold")
        print("-" * 88)
        for model_name, res in model_results.items():
            s = res["summary"]
            print(
                f"  {model_name:<25} | TP Stays={s['n_tp_stays']:>2} | "
                f"Mean={_fmt_stat(s['mean_hours']):>5}h | Median={_fmt_stat(s['median_hours']):>5}h | "
                f"IQR={_fmt_stat(s['iqr_hours']):>5}h | Range=[{_fmt_stat(s['min_hours'])}, {_fmt_stat(s['max_hours'])}]h"
            )
        print("=" * 88)
        print(f"[INFO] Lead-time distribution PNG saved to: {target_png.as_posix()}")
        print(f"[INFO] JSON summary saved to:               {target_json.as_posix()}")
        print(f"[INFO] Markdown report saved to:            {target_md.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute early warning lead-time distributions across true-positive ICU stay predictions."
    )
    parser.add_argument("--cohort-path", type=Path, default=None, help="Path to cohort CSV.")
    parser.add_argument("--output-png", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--output-json", type=Path, default=None, help="Output JSON summary path.")
    parser.add_argument("--output-md", type=Path, default=None, help="Output Markdown summary path.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Alert probability threshold (default: 0.5).")
    parser.add_argument("--n-splits", type=int, default=5, help="GroupKFold splits (default: 5).")
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG resolution (default: 300).")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal summary output.")
    args = parser.parse_args()

    exit_code = run_lead_time_analysis(
        cohort_path=args.cohort_path,
        output_png=args.output_png,
        output_json=args.output_json,
        output_md=args.output_md,
        threshold=args.threshold,
        n_splits=args.n_splits,
        dpi=args.dpi,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
