"""
Brier Calibration Score & Reliability Curve Generator.

Computes Brier calibration scores, Expected Calibration Error (ECE), Maximum
Calibration Error (MCE), and binned reliability curve data (mean predicted
probability vs fraction of positives) across baseline and boosting models,
renders reliability diagrams to outputs/calibration_curve.png (closing figures
via plt.close('all')), and exports structured JSON and zero-emoji Markdown
calibration summaries.

Assigned for Week 6 Task 6.5 (Issue #158).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import (
    LightGBMEstimatorWrapper,
    RespiratoryPredictorSuite,
    SklearnEstimatorWrapper,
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
DEFAULT_OUTPUT_PNG = Path("outputs") / "calibration_curve.png"
DEFAULT_OUTPUT_JSON = Path("outputs") / "calibration_summary.json"
DEFAULT_OUTPUT_MD = Path("outputs") / "calibration_report.md"

MODEL_COLORS = {
    "Logistic Regression (L2)": "#1d3557",
    "Random Forest": "#2a9d8f",
    "LightGBM": "#e76f51",
    "XGBoost": "#d90429",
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


def compute_calibration_data(
    y_true: Any,
    y_prob: Any,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> Dict[str, Any]:
    """
    Computes Brier calibration score, Expected Calibration Error (ECE),
    Maximum Calibration Error (MCE), bin counts, and reliability curve coordinates
    (mean_predicted_value vs fraction_of_positives).
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")

    y_t = np.asarray(y_true, dtype=float).ravel()
    y_p = np.asarray(y_prob, dtype=float).ravel()
    if y_t.shape[0] != y_p.shape[0]:
        raise ValueError(f"Length mismatch: y_true ({y_t.shape[0]}) vs y_prob ({y_p.shape[0]}).")
    if y_t.shape[0] == 0:
        raise ValueError("Input arrays must not be empty.")

    mask = np.isfinite(y_t) & np.isfinite(y_p)
    y_t = y_t[mask].astype(int)
    y_p = np.clip(y_p[mask], 0.0, 1.0)
    if len(y_t) == 0:
        raise ValueError("No finite observations remain after filtering NaN/Inf values.")

    brier = float(brier_score_loss(y_t, y_p))

    frac_pos, mean_pred = calibration_curve(y_t, y_p, n_bins=n_bins, strategy=strategy)

    # Compute exact sample counts per uniform bin in [0, 1]
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(y_p, bin_edges[1:-1], right=True)
    full_bin_counts = [int(np.sum(bin_indices == b)) for b in range(n_bins)]

    non_empty_counts = [c for c in full_bin_counts if c > 0]
    total_n = len(y_t)
    if len(non_empty_counts) == len(frac_pos) and total_n > 0:
        abs_diffs = np.abs(frac_pos - mean_pred)
        weights = np.asarray(non_empty_counts, dtype=float) / float(total_n)
        ece = float(np.sum(weights * abs_diffs))
        mce = float(np.max(abs_diffs))
    else:
        abs_diffs = np.abs(frac_pos - mean_pred) if len(frac_pos) > 0 else np.array([0.0])
        ece = float(np.mean(abs_diffs))
        mce = float(np.max(abs_diffs))

    return {
        "brier_score": round(brier, 6),
        "ece": round(ece, 6),
        "mce": round(mce, 6),
        "n_samples": int(total_n),
        "n_positive": int(np.sum(y_t == 1)),
        "n_bins": int(n_bins),
        "mean_predicted_value": [round(float(x), 6) for x in mean_pred],
        "fraction_of_positives": [round(float(x), 6) for x in frac_pos],
        "bin_counts": full_bin_counts,
        "non_empty_bin_counts": non_empty_counts,
    }


def compare_model_calibrations(
    y_true: Any,
    model_probs: Mapping[str, Any],
    n_bins: int = 10,
    strategy: str = "uniform",
) -> Dict[str, Dict[str, Any]]:
    """Computes Brier calibration metrics and reliability curves for one or more models."""
    if not model_probs:
        raise ValueError("model_probs must contain at least one model.")

    return {
        str(model_name): compute_calibration_data(
            y_true, y_prob, n_bins=n_bins, strategy=strategy
        )
        for model_name, y_prob in model_probs.items()
    }


def evaluate_cohort_calibrations(
    cohort_path: Path,
    n_splits: int = 5,
    n_bins: int = 10,
    random_state: int = 42,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Runs 5-fold GroupKFold OOF evaluation across baseline (Logistic Regression,
    Random Forest) and boosting (LightGBM, XGBoost) models and computes calibration metrics.
    """
    df = pd.read_csv(cohort_path, low_memory=False)
    suite = RespiratoryPredictorSuite(
        config=TrainingConfig(
            data_path=str(cohort_path),
            target_column="target_deterioration_lead",
            n_splits=n_splits,
            random_state=random_state,
        )
    )
    prepared_df, feature_cols = suite.prepare_features(df)
    y_true = prepared_df["target_deterioration_lead"].to_numpy(dtype=int)

    factories: Dict[str, Any] = {
        "Logistic Regression (L2)": lambda: build_logistic_baseline(random_state=random_state),
        "Random Forest": lambda: build_random_forest_baseline(
            n_estimators=100, max_depth=8, random_state=random_state
        ),
    }

    # Include LightGBM and XGBoost if available in environment
    try:
        LightGBMEstimatorWrapper(n_estimators=100, max_depth=5, random_state=random_state)
        factories["LightGBM"] = lambda: SklearnEstimatorWrapper(
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    LightGBMEstimatorWrapper(
                        n_estimators=100, max_depth=5, learning_rate=0.05, random_state=random_state
                    ).estimator,
                ),
            ])
        )
    except ImportError:
        pass

    try:
        XGBoostEstimatorWrapper(n_estimators=100, max_depth=4, random_state=random_state)
        factories["XGBoost"] = lambda: SklearnEstimatorWrapper(
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    XGBoostEstimatorWrapper(
                        n_estimators=100, max_depth=4, learning_rate=0.05, random_state=random_state
                    ).estimator,
                ),
            ])
        )
    except ImportError:
        pass

    model_oof_probs: Dict[str, np.ndarray] = {}
    for model_name, factory in factories.items():
        eval_res = evaluate_model_groupkfold(
            df=prepared_df,
            feature_cols=feature_cols,
            estimator_factory=factory,
            target_col="target_deterioration_lead",
            group_col="subject_id",
            n_splits=n_splits,
            random_state=random_state,
        )
        model_oof_probs[model_name] = eval_res["oof_probabilities"]

    cal_results = compare_model_calibrations(y_true, model_oof_probs, n_bins=n_bins)
    metadata = {
        "cohort_path": cohort_path.as_posix(),
        "n_rows": int(len(prepared_df)),
        "n_patients": int(prepared_df["subject_id"].nunique()),
        "n_features": int(len(feature_cols)),
        "n_splits": int(n_splits),
        "n_bins": int(n_bins),
    }
    return cal_results, model_oof_probs, metadata


def render_calibration_curves(
    calibration_results: Mapping[str, Mapping[str, Any]],
    output_path: Path,
    model_probs: Optional[Mapping[str, np.ndarray]] = None,
    dpi: int = 300,
) -> Path:
    """
    Renders a reliability diagram (and optional predicted probability histogram)
    across models, saving to output_path and calling plt.close('all').
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, (ax_rel, ax_hist) = plt.subplots(
            2,
            1,
            figsize=(10, 9),
            gridspec_kw={"height_ratios": [3, 1]},
            sharex=True,
            constrained_layout=True,
        )

        ax_rel.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            color="#6c757d",
            linestyle="--",
            linewidth=1.5,
            label="Perfectly Calibrated (y = x)",
            zorder=2,
        )

        fallback_colors = ["#1d3557", "#2a9d8f", "#e76f51", "#d90429", "#6d597a"]
        for idx, (model_name, res) in enumerate(calibration_results.items()):
            color = MODEL_COLORS.get(model_name, fallback_colors[idx % len(fallback_colors)])
            ax_rel.plot(
                res["mean_predicted_value"],
                res["fraction_of_positives"],
                marker="o",
                markersize=6,
                linewidth=2.2,
                color=color,
                label=f"{model_name} (Brier={res['brier_score']:.4f}, ECE={res['ece']:.4f})",
                zorder=4,
            )

            if model_probs is not None and model_name in model_probs:
                ax_hist.hist(
                    model_probs[model_name],
                    bins=np.linspace(0.0, 1.0, int(res["n_bins"]) + 1),
                    histtype="step",
                    linewidth=2.0,
                    color=color,
                    label=model_name,
                )
            else:
                bin_centers = np.linspace(0.05, 0.95, len(res["bin_counts"]))
                ax_hist.bar(
                    bin_centers,
                    res["bin_counts"],
                    width=0.07,
                    alpha=0.35,
                    color=color,
                    label=model_name,
                )

        ax_rel.set_title(
            "Model Probability Calibration: Reliability Curves & Brier Scores",
            fontsize=13.5,
            fontweight="bold",
            pad=10,
        )
        ax_rel.set_ylabel("Fraction of Positives (Observed Event Rate)", fontsize=11, fontweight="semibold")
        ax_rel.set_xlim(-0.02, 1.02)
        ax_rel.set_ylim(-0.02, 1.02)
        ax_rel.grid(True, linestyle="--", alpha=0.45)
        ax_rel.legend(loc="upper left", fontsize=9.0, framealpha=0.92)

        ax_hist.set_xlabel("Mean Predicted Probability", fontsize=11, fontweight="semibold")
        ax_hist.set_ylabel("Count", fontsize=10.5, fontweight="semibold")
        ax_hist.grid(True, linestyle="--", alpha=0.45)
        ax_hist.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def export_calibration_json(
    calibration_results: Mapping[str, Mapping[str, Any]],
    output_path: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Exports structured calibration summary metrics and binned curves to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata or {},
        "models": {k: dict(v) for k, v in calibration_results.items()},
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def generate_calibration_markdown(
    calibration_results: Mapping[str, Mapping[str, Any]],
    output_path: Optional[Path] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Generates a zero-emoji Markdown calibration summary report."""
    lines: List[str] = []
    lines.append("# Model Calibration & Brier Score Report")
    lines.append("")
    lines.append("> **Week 6 Task 6.5 Deliverable** | Issue: `#158`")
    lines.append("")
    if metadata:
        lines.append(f"- **Cohort Source**: `{metadata.get('cohort_path', '')}`")
        lines.append(
            f"- **Evaluation Scope**: `{metadata.get('n_rows', 0):,}` rows across "
            f"`{metadata.get('n_patients', 0):,}` patients (`{metadata.get('n_splits', 5)}`-fold GroupKFold, "
            f"`{metadata.get('n_bins', 10)}` bins)"
        )
        lines.append("")

    lines.append("## 1. Brier Calibration & Error Summary")
    lines.append("")
    lines.append("| Model | Brier Score | ECE | MCE | Samples (N) | Positives |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for model_name, res in calibration_results.items():
        lines.append(
            f"| **{model_name}** | `{res['brier_score']:.4f}` | `{res['ece']:.4f}` | "
            f"`{res['mce']:.4f}` | `{res['n_samples']:,}` | `{res['n_positive']:,}` |"
        )
    lines.append("")
    lines.append("---")
    lines.append("*Generated by `scripts/plot_calibration_curve.py` for MIMIC-IV Ventilator System.*")
    lines.append("")

    content = "\n".join(lines)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
    return content


def run_calibration_analysis(
    cohort_path: Optional[Path] = None,
    output_png: Optional[Path] = None,
    output_json: Optional[Path] = None,
    output_md: Optional[Path] = None,
    n_splits: int = 5,
    n_bins: int = 10,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Executes 5-fold GroupKFold OOF calibration evaluation, plotting, and exports."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png

    target_json = Path(output_json) if output_json else (PROJECT_ROOT / DEFAULT_OUTPUT_JSON)
    if not target_json.is_absolute():
        target_json = PROJECT_ROOT / target_json

    target_md = Path(output_md) if output_md else (PROJECT_ROOT / DEFAULT_OUTPUT_MD)
    if not target_md.is_absolute():
        target_md = PROJECT_ROOT / target_md

    try:
        resolved_source = resolve_cohort_path(cohort_path=cohort_path)
        cal_results, model_oof_probs, metadata = evaluate_cohort_calibrations(
            cohort_path=resolved_source,
            n_splits=n_splits,
            n_bins=n_bins,
        )
    except Exception as exc:
        print(f"[ERROR] Failed to compute calibration curves: {exc}", file=sys.stderr)
        return 1

    if not quiet:
        print("=" * 82)
        print("MIMIC-IV BRIER CALIBRATION & RELIABILITY CURVE SUMMARY")
        print("=" * 82)
        print(f"[*] Cohort Source: {resolved_source.as_posix()}")
        print(f"[*] Scope:         {metadata['n_rows']:,} rows | {metadata['n_patients']:,} patients | {n_bins} bins")
        print("-" * 82)
        for model_name, res in cal_results.items():
            print(
                f"  {model_name:<26} | Brier = {res['brier_score']:.4f} | "
                f"ECE = {res['ece']:.4f} | MCE = {res['mce']:.4f}"
            )
        print("=" * 82)

    render_calibration_curves(cal_results, output_path=target_png, model_probs=model_oof_probs, dpi=dpi)
    export_calibration_json(cal_results, output_path=target_json, metadata=metadata)
    generate_calibration_markdown(cal_results, output_path=target_md, metadata=metadata)

    if not quiet:
        print(f"\n[INFO] Calibration curve saved to: {target_png.as_posix()}")
        print(f"[INFO] Calibration JSON saved to:  {target_json.as_posix()}")
        print(f"[INFO] Calibration MD saved to:    {target_md.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate Brier calibration scores and plot reliability curves."
    )
    parser.add_argument("--cohort-path", type=Path, default=None, help="Path to cohort CSV.")
    parser.add_argument("--output-png", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--output-json", type=Path, default=None, help="Output JSON summary path.")
    parser.add_argument("--output-md", type=Path, default=None, help="Output Markdown summary path.")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of GroupKFold splits.")
    parser.add_argument("--n-bins", type=int, default=10, help="Number of calibration bins.")
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG DPI.")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    args = parser.parse_args()

    exit_code = run_calibration_analysis(
        cohort_path=args.cohort_path,
        output_png=args.output_png,
        output_json=args.output_json,
        output_md=args.output_md,
        n_splits=args.n_splits,
        n_bins=args.n_bins,
        dpi=args.dpi,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
