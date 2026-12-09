"""
Comparative ROC Curves Plotter: Logistic Regression (L2) vs Random Forest.

Generates 5-fold patient-level GroupKFold out-of-fold (OOF) predictions using
Week 5 baseline trainers in src/models/trainer.py (zero patient leakage),
computes ROC curve coordinates and AUROC via scripts/evaluation_metrics.py,
and renders overlaid ROC curves with diagonal random baseline to
outputs/roc_comparison.png (closing figures cleanly via plt.close('all')).

Assigned for Week 6 Task 6.1 (Issue #154).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluation_metrics import compute_roc_curve_data
from src.models.trainer import (
    RespiratoryPredictorSuite,
    TrainingConfig,
    build_logistic_baseline,
    build_random_forest_baseline,
    evaluate_model_groupkfold,
)

DEFAULT_COHORT_CANDIDATES = [
    Path("outputs") / "respiratory_cohort.csv",
    Path("outputs") / "processed_mimic_cohort.csv",
]
DEFAULT_OUTPUT_PNG = Path("outputs") / "roc_comparison.png"

MODEL_COLORS = {
    "Logistic Regression (L2)": "#1d3557",
    "Random Forest": "#2a9d8f",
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


def generate_oof_roc_comparison(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str = "target_deterioration_lead",
    group_col: str = "subject_id",
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Runs 5-fold patient-level GroupKFold OOF evaluation for Logistic Regression (L2)
    and Random Forest, then computes ROC curve data using evaluation_metrics.py.
    """
    model_factories = {
        "Logistic Regression (L2)": lambda: build_logistic_baseline(random_state=random_state),
        "Random Forest": lambda: build_random_forest_baseline(
            n_estimators=100, max_depth=8, random_state=random_state
        ),
    }

    y_true = df[target_col].to_numpy(dtype=int)
    roc_results: Dict[str, Dict[str, Any]] = {}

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
        roc_data = compute_roc_curve_data(y_true, oof_probs)
        mean_m = eval_res["mean_metrics"]

        roc_results[model_name] = {
            **roc_data,
            "fold_auroc_mean": round(float(mean_m.auroc), 4),
            "fold_auroc_std": round(float(mean_m.auroc_std), 4),
            "oof_auprc": round(float(eval_res["oof_metrics"].auprc), 4),
        }

    metadata = {
        "n_rows": int(len(df)),
        "n_patients": int(df[group_col].nunique()),
        "n_features": int(len(feature_cols)),
        "n_splits": int(n_splits),
        "positive_rate_pct": round(float(y_true.mean() * 100.0), 2),
    }
    return roc_results, metadata


def render_roc_comparison(
    roc_results: Dict[str, Dict[str, Any]],
    output_path: Path,
    metadata: Optional[Dict[str, Any]] = None,
    dpi: int = 300,
) -> Path:
    """
    Renders overlaid ROC curves for Logistic Regression vs Random Forest with AUROC
    scores and diagonal random baseline, saving to output_path and calling plt.close('all').
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)

        ax.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            color="#6c757d",
            linestyle="--",
            linewidth=1.5,
            label="Random Classifier (AUROC = 0.500)",
            zorder=2,
        )

        for model_name, res in roc_results.items():
            color = MODEL_COLORS.get(model_name, "#e76f51")
            auroc_val = res.get("auroc")
            auroc_lbl = f"{auroc_val:.4f}" if auroc_val is not None else "N/A"
            fold_mean = res.get("fold_auroc_mean")
            fold_std = res.get("fold_auroc_std")
            fold_info = f" | Fold Mean: {fold_mean:.3f} +/- {fold_std:.3f}" if fold_mean is not None else ""

            ax.plot(
                res["fpr"],
                res["tpr"],
                color=color,
                linewidth=2.5,
                label=f"{model_name} (OOF AUROC = {auroc_lbl}{fold_info})",
                zorder=4,
            )

        if metadata:
            info_text = (
                f"5-Fold Patient GroupKFold (Zero Leakage)\n"
                f"Rows: {metadata['n_rows']:,} | Patients: {metadata['n_patients']:,}\n"
                f"Features: {metadata['n_features']} | Pos Rate: {metadata['positive_rate_pct']:.2f}%"
            )
            ax.text(
                0.97,
                0.15,
                info_text,
                transform=ax.transAxes,
                fontsize=9.0,
                ha="right",
                va="bottom",
                bbox={
                    "boxstyle": "round,pad=0.45",
                    "facecolor": "white",
                    "edgecolor": "#adb5bd",
                    "alpha": 0.93,
                },
                zorder=5,
            )

        ax.set_title(
            "Comparative ROC Curves: Logistic Regression (L2) vs Random Forest",
            fontsize=13.5,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="semibold")
        ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="semibold")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(loc="lower right", fontsize=9.0, framealpha=0.92)

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def run_roc_comparison(
    cohort_path: Optional[Path] = None,
    output_png: Optional[Path] = None,
    n_splits: int = 5,
    random_state: int = 42,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Executes 5-fold GroupKFold baseline OOF evaluation and renders ROC comparison plot."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png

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
        roc_results, metadata = generate_oof_roc_comparison(
            df=prepared_df,
            feature_cols=feature_cols,
            target_col="target_deterioration_lead",
            group_col="subject_id",
            n_splits=n_splits,
            random_state=random_state,
        )
    except Exception as exc:
        print(f"[ERROR] Failed to generate comparative ROC curves: {exc}", file=sys.stderr)
        return 1

    if not quiet:
        print("=" * 80)
        print("MIMIC-IV COMPARATIVE ROC CURVES: LOGISTIC REGRESSION VS RANDOM FOREST")
        print("=" * 80)
        print(f"[*] Cohort Source: {resolved_source.as_posix()}")
        print(f"[*] Scope:         {metadata['n_rows']:,} rows | {metadata['n_patients']:,} patients | {metadata['n_features']} features")
        print("-" * 80)
        for model_name, res in roc_results.items():
            print(
                f"  {model_name:<26} | OOF AUROC = {res['auroc']:.4f} | "
                f"Fold Mean = {res['fold_auroc_mean']:.4f} (+/- {res['fold_auroc_std']:.4f}) | "
                f"OOF AUPRC = {res['oof_auprc']:.4f}"
            )
        print("=" * 80)

    render_roc_comparison(roc_results, output_path=target_png, metadata=metadata, dpi=dpi)
    if not quiet:
        print(f"\n[INFO] ROC comparison plot saved cleanly to: {target_png.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot comparative ROC curves for Logistic Regression vs Random Forest."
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
        help="Output PNG path (default: outputs/roc_comparison.png).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of patient GroupKFold splits (default: 5).",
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

    exit_code = run_roc_comparison(
        cohort_path=args.cohort_path,
        output_png=args.output_png,
        n_splits=args.n_splits,
        dpi=args.dpi,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
