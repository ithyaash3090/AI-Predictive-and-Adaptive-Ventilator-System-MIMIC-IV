"""
Publication-Grade Multi-Model Benchmark Table Generator.

Runs 5-fold patient-grouped (GroupKFold) cross-validation strictly on
physiological and temporal features (zero ICD/diagnosis leakage) across all
4 project models:
1. Logistic Regression (L2)
2. Random Forest
3. LightGBM
4. XGBoost

Computes AUROC (mean +/- std), AUPRC (mean +/- std), Sensitivity, Specificity,
Precision, F1, Brier score, and calibrated threshold metrics (targeting
Specificity >= 0.95 via calibrate_threshold_for_specificity), prints a structured
summary to stdout, and exports a strict zero-emoji Markdown benchmark report to
outputs/final_benchmark.md suitable for direct inclusion in the academic paper.

Assigned for Week 7 Task 7.5 (Issue #176).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import (
    LightGBMEstimatorWrapper,
    RespiratoryPredictorSuite,
    SklearnEstimatorWrapper,
    TrainingConfig,
    XGBoostEstimatorWrapper,
    build_random_forest_baseline,
    calibrate_threshold_for_specificity,
    evaluate_model_groupkfold,
)

DEFAULT_COHORT_CANDIDATES = [
    Path("outputs") / "respiratory_cohort.csv",
    Path("outputs") / "processed_mimic_cohort.csv",
]
DEFAULT_OUTPUT_MD = Path("outputs") / "final_benchmark.md"

MODEL_ORDER = (
    "Logistic Regression (L2)",
    "Random Forest",
    "LightGBM",
    "XGBoost",
)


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


def _build_logistic_estimator(random_state: int = 42) -> SklearnEstimatorWrapper:
    """Builds L2 Logistic Regression pipeline compatible with all scikit-learn versions."""
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
    ])
    return SklearnEstimatorWrapper(pipeline)


def compute_threshold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Computes Sensitivity, Specificity, Precision, F1, and confusion counts at threshold."""
    y_t = np.asarray(y_true, dtype=int).ravel()
    y_p = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_p >= float(threshold)).astype(int)

    cm = confusion_matrix(y_t, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    sens = float(recall_score(y_t, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(precision_score(y_t, y_pred, zero_division=0))
    f1 = float(f1_score(y_t, y_pred, zero_division=0))

    return {
        "threshold": float(threshold),
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def evaluate_all_models(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str = "target_deterioration_lead",
    group_col: str = "subject_id",
    n_splits: int = 5,
    target_specificity: float = 0.95,
    random_state: int = 42,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Evaluates Logistic Regression (L2), Random Forest, LightGBM, and XGBoost
    via 5-fold patient GroupKFold and computes default + calibrated threshold metrics.
    """
    model_factories = {
        "Logistic Regression (L2)": lambda: _build_logistic_estimator(random_state=random_state),
        "Random Forest": lambda: build_random_forest_baseline(
            n_estimators=100, max_depth=8, random_state=random_state
        ),
        "LightGBM": lambda: LightGBMEstimatorWrapper(random_state=random_state),
        "XGBoost": lambda: XGBoostEstimatorWrapper(random_state=random_state),
    }

    y_true = df[target_col].to_numpy(dtype=int)
    results: Dict[str, Dict[str, Any]] = {}

    for model_name in MODEL_ORDER:
        factory = model_factories[model_name]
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
        mean_m = eval_res["mean_metrics"]
        oof_m = eval_res["oof_metrics"]

        cal_res = calibrate_threshold_for_specificity(
            y_true=y_true,
            y_prob=oof_probs,
            target_specificity=target_specificity,
        )
        cal_metrics = compute_threshold_metrics(y_true, oof_probs, threshold=cal_res.threshold)

        results[model_name] = {
            "auroc_mean": float(mean_m.auroc),
            "auroc_std": float(mean_m.auroc_std),
            "auprc_mean": float(mean_m.auprc),
            "auprc_std": float(mean_m.auprc_std),
            "oof_auroc": float(oof_m.auroc),
            "oof_auprc": float(oof_m.auprc),
            "sensitivity": float(oof_m.sensitivity),
            "specificity": float(oof_m.specificity),
            "precision": float(oof_m.precision),
            "f1": float(oof_m.f1),
            "brier": float(oof_m.brier),
            "calibrated": cal_metrics,
        }

    metadata = {
        "n_rows": int(len(df)),
        "n_patients": int(df[group_col].nunique()),
        "n_stays": int(df["stay_id"].nunique()) if "stay_id" in df.columns else 0,
        "n_positives": int(y_true.sum()),
        "positive_rate_pct": round(float(y_true.mean() * 100.0), 2),
        "n_features": int(len(feature_cols)),
        "n_splits": int(n_splits),
        "target_specificity": float(target_specificity),
    }
    return results, metadata


def format_benchmark_markdown(
    results: Mapping[str, Mapping[str, Any]],
    metadata: Mapping[str, Any],
) -> str:
    """Formats publication-grade zero-emoji Markdown tables for all 4 models."""
    lines = [
        "# Final Multi-Model Clinical Benchmark Report",
        "",
        "## Experimental Protocol & Cohort Scope",
        "",
        f"- **Evaluation Scheme**: {metadata.get('n_splits', 5)}-Fold Patient-Level GroupKFold (zero patient or stay leakage)",
        f"- **Cohort Size**: {metadata.get('n_rows', 0):,} hourly observations across {metadata.get('n_patients', 0):,} patients ({metadata.get('n_stays', 0):,} ICU stays)",
        f"- **Positive Deterioration Rate**: {metadata.get('n_positives', 0):,} / {metadata.get('n_rows', 0):,} ({metadata.get('positive_rate_pct', 0.0):.2f}%)",
        f"- **Feature Set**: {metadata.get('n_features', 0)} physiological and temporal features (zero ICD/diagnosis leakage)",
        f"- **Calibration Target**: Specificity >= {metadata.get('target_specificity', 0.95):.2f} for ICU false-alarm suppression",
        "",
        "## Table 1: Overall Discrimination, Classification (Threshold = 0.50), and Calibration",
        "",
        "| Model | AUROC (Mean +/- Std) | AUPRC (Mean +/- Std) | Sensitivity | Specificity | Precision | F1 | Brier |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for model_name in MODEL_ORDER:
        if model_name not in results:
            continue
        r = results[model_name]
        lines.append(
            f"| {model_name} | "
            f"{r['auroc_mean']:.4f} +/- {r['auroc_std']:.4f} | "
            f"{r['auprc_mean']:.4f} +/- {r['auprc_std']:.4f} | "
            f"{r['sensitivity']:.4f} | "
            f"{r['specificity']:.4f} | "
            f"{r['precision']:.4f} | "
            f"{r['f1']:.4f} | "
            f"{r['brier']:.4f} |"
        )

    lines.extend([
        "",
        f"## Table 2: Calibrated Operating Point Metrics (Target Specificity >= {metadata.get('target_specificity', 0.95):.2f})",
        "",
        "| Model | Calibrated Threshold | Cal. Sensitivity | Cal. Specificity | Cal. Precision | Cal. F1 | TP / FP / TN / FN |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for model_name in MODEL_ORDER:
        if model_name not in results:
            continue
        c = results[model_name]["calibrated"]
        lines.append(
            f"| {model_name} | "
            f"{c['threshold']:.4f} | "
            f"{c['sensitivity']:.4f} | "
            f"{c['specificity']:.4f} | "
            f"{c['precision']:.4f} | "
            f"{c['f1']:.4f} | "
            f"{c['tp']} / {c['fp']} / {c['tn']} / {c['fn']} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_final_benchmark(
    cohort_path: Optional[Path] = None,
    output_md: Optional[Path] = None,
    n_splits: int = 5,
    target_specificity: float = 0.95,
    random_state: int = 42,
    quiet: bool = False,
) -> int:
    """Runs 5-fold GroupKFold evaluation across all 4 models and writes outputs/final_benchmark.md."""
    target_md = Path(output_md) if output_md else (PROJECT_ROOT / DEFAULT_OUTPUT_MD)
    if not target_md.is_absolute():
        target_md = PROJECT_ROOT / target_md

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
        results, metadata = evaluate_all_models(
            df=prepared_df,
            feature_cols=feature_cols,
            target_col="target_deterioration_lead",
            group_col="subject_id",
            n_splits=n_splits,
            target_specificity=target_specificity,
            random_state=random_state,
        )
    except Exception as exc:
        print(f"[ERROR] Failed to generate final benchmark report: {exc}", file=sys.stderr)
        return 1

    md_content = format_benchmark_markdown(results, metadata)
    target_md.parent.mkdir(parents=True, exist_ok=True)
    target_md.write_text(md_content, encoding="utf-8")

    if not quiet:
        print("=" * 96)
        print("MIMIC-IV FINAL MULTI-MODEL CLINICAL BENCHMARK (5-FOLD PATIENT GROUPKFOLD)")
        print("=" * 96)
        print(f"[*] Cohort Source: {resolved_source.as_posix()}")
        print(
            f"[*] Scope:         {metadata['n_rows']:,} rows | {metadata['n_patients']:,} patients | "
            f"{metadata['n_features']} features | Pos: {metadata['positive_rate_pct']:.2f}%"
        )
        print("-" * 96)
        for model_name in MODEL_ORDER:
            r = results[model_name]
            c = r["calibrated"]
            print(
                f"  {model_name:<25} | AUROC={r['auroc_mean']:.4f}+/-{r['auroc_std']:.4f} | "
                f"AUPRC={r['auprc_mean']:.4f}+/-{r['auprc_std']:.4f} | Brier={r['brier']:.4f} | "
                f"CalThr={c['threshold']:.3f} (Sens={c['sensitivity']:.3f}, Spec={c['specificity']:.3f})"
            )
        print("=" * 96)
        print(f"[INFO] Final benchmark Markdown saved to: {target_md.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate publication-grade 4-model benchmark Markdown table."
    )
    parser.add_argument("--cohort-path", type=Path, default=None, help="Path to cohort CSV.")
    parser.add_argument("--output-md", type=Path, default=None, help="Output Markdown path.")
    parser.add_argument("--n-splits", type=int, default=5, help="GroupKFold splits (default: 5).")
    parser.add_argument(
        "--target-specificity",
        type=float,
        default=0.95,
        help="Target specificity for calibrated threshold metrics (default: 0.95).",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    args = parser.parse_args()

    exit_code = run_final_benchmark(
        cohort_path=args.cohort_path,
        output_md=args.output_md,
        n_splits=args.n_splits,
        target_specificity=args.target_specificity,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
