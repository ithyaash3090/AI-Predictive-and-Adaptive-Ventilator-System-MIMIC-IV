"""
Baseline Model Performance Markdown Summary Generator.

Runs 5-fold patient-grouped (GroupKFold) cross-validation strictly on
physiological and temporal features (zero ICD/diagnosis leakage) for:
1. Logistic Regression (L2)
2. Random Forest

Computes AUROC, AUPRC, Sensitivity, Specificity, F1, and Brier score,
prints a structured summary to stdout, and exports a zero-emoji Markdown
summary table to outputs/baseline_report.md.

Assigned for Week 5 Task 5.9 (Issue #124).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import (
    RespiratoryPredictorSuite,
    SklearnEstimatorWrapper,
    TrainingConfig,
)

DEFAULT_COHORT_CANDIDATES = [
    Path("outputs") / "respiratory_cohort.csv",
    Path("outputs") / "processed_mimic_cohort.csv",
]
DEFAULT_OUTPUT_MD = Path("outputs") / "baseline_report.md"

FORBIDDEN_LEAKAGE_PREFIXES = ("has_", "gt_", "pred_", "flag_")
FORBIDDEN_LEAKAGE_EXACT = {
    "total_diagnoses",
    "instant_deterioration",
    "target_deterioration_lead",
    "deterioration_next_4h",
    "subject_id",
    "hadm_id",
    "stay_id",
    "timestamp",
}

BASELINE_MODEL_ORDER = ("Logistic Regression (L2)", "Random Forest")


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


def verify_zero_icd_leakage(features: List[str]) -> None:
    """Asserts that no ICD diagnosis flags or target leakage columns appear in features."""
    violations = [
        f for f in features
        if f.startswith(FORBIDDEN_LEAKAGE_PREFIXES) or f in FORBIDDEN_LEAKAGE_EXACT
    ]
    if violations:
        raise ValueError(f"Forbidden ICD/leakage columns detected in feature set: {violations}")


def build_baseline_suite(
    cohort_path: Path,
    n_splits: int = 5,
    random_state: int = 42,
    threshold: float = 0.5,
) -> RespiratoryPredictorSuite:
    """Constructs a RespiratoryPredictorSuite configured with L2 Logistic Regression and Random Forest."""
    cfg = TrainingConfig(
        data_path=str(cohort_path),
        target_column="target_deterioration_lead",
        n_splits=n_splits,
        random_state=random_state,
        classification_threshold=threshold,
    )
    suite = RespiratoryPredictorSuite(config=cfg)

    suite.register_estimator(
        "Logistic Regression (L2)",
        SklearnEstimatorWrapper(
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ])
        ),
    )

    suite.register_estimator(
        "Random Forest",
        SklearnEstimatorWrapper(
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=8,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ])
        ),
    )
    return suite


def evaluate_baseline_models(
    cohort_path: Path,
    n_splits: int = 5,
    random_state: int = 42,
    threshold: float = 0.5,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Runs 5-fold patient-grouped GroupKFold evaluation strictly on physiological
    and temporal features and returns (model_rows, metadata).
    """
    df = pd.read_csv(cohort_path, low_memory=False)
    suite = build_baseline_suite(
        cohort_path=cohort_path,
        n_splits=n_splits,
        random_state=random_state,
        threshold=threshold,
    )

    _, features = suite.prepare_features(df)
    verify_zero_icd_leakage(features)

    results = suite.train_and_benchmark()

    model_rows: List[Dict[str, Any]] = []
    for model_name in BASELINE_MODEL_ORDER:
        m = results[model_name]
        model_rows.append({
            "model": model_name,
            "auroc": round(float(m["auroc"]), 4),
            "auroc_std": round(float(m.get("auroc_std", 0.0)), 4),
            "auprc": round(float(m["auprc"]), 4),
            "auprc_std": round(float(m.get("auprc_std", 0.0)), 4),
            "sensitivity": round(float(m["sensitivity"]), 4),
            "specificity": round(float(m["specificity"]), 4),
            "f1": round(float(m["f1"]), 4),
            "brier": round(float(m["brier"]), 4),
        })

    metadata = {
        "cohort_path": cohort_path.as_posix(),
        "n_rows": int(len(df)),
        "n_patients": int(df["subject_id"].nunique()) if "subject_id" in df.columns else 0,
        "n_stays": int(df["stay_id"].nunique()) if "stay_id" in df.columns else 0,
        "n_features": int(len(features)),
        "n_splits": n_splits,
        "threshold": threshold,
        "positive_rate_pct": round(float(df["target_deterioration_lead"].mean() * 100.0), 2),
    }
    return model_rows, metadata


def format_terminal_summary(
    model_rows: List[Dict[str, Any]],
    metadata: Dict[str, Any],
) -> str:
    """Formats baseline model comparison table for stdout."""
    lines: List[str] = []
    lines.append("=" * 94)
    lines.append("MIMIC-IV BASELINE MODEL PERFORMANCE SUMMARY (5-FOLD GROUPKFOLD)")
    lines.append("Week 5 Task 5.9: Physiological & Temporal Features (Zero ICD Leakage)")
    lines.append("=" * 94)
    lines.append(f"[*] Cohort Source:  {metadata['cohort_path']}")
    lines.append(
        f"[*] Cohort Scope:   {metadata['n_rows']:,} hourly rows | {metadata['n_patients']:,} patients | "
        f"{metadata['n_stays']:,} ICU stays | {metadata['n_features']} features"
    )
    lines.append(f"[*] Target Rate:    {metadata['positive_rate_pct']:.2f}% | Threshold: {metadata['threshold']:.2f}")
    lines.append("-" * 94)
    lines.append(
        f"{'Model':<26} {'AUROC':>14} {'AUPRC':>14} "
        f"{'Sens':>8} {'Spec':>8} {'F1':>8} {'Brier':>8}"
    )
    lines.append("-" * 94)

    for r in model_rows:
        auroc_s = f"{r['auroc']:.4f} (+/-{r['auroc_std']:.3f})"
        auprc_s = f"{r['auprc']:.4f} (+/-{r['auprc_std']:.3f})"
        lines.append(
            f"{r['model']:<26} "
            f"{auroc_s:>14} "
            f"{auprc_s:>14} "
            f"{r['sensitivity']:>8.4f} "
            f"{r['specificity']:>8.4f} "
            f"{r['f1']:>8.4f} "
            f"{r['brier']:>8.4f}"
        )

    lines.append("=" * 94)
    return "\n".join(lines)


def generate_markdown_report(
    model_rows: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    output_path: Optional[Path] = None,
) -> str:
    """Generates a zero-emoji Markdown baseline performance summary table."""
    lines: List[str] = []
    lines.append("# Baseline Model Performance Summary Report")
    lines.append("")
    lines.append("> **Week 5 Task 5.9 Deliverable** | Issue: `#124`")
    lines.append("")
    lines.append("## 1. Evaluation Protocol & Leakage Controls")
    lines.append("")
    lines.append(f"- **Cohort Source**: `{metadata['cohort_path']}`")
    lines.append(
        f"- **Cohort Dimensions**: `{metadata['n_rows']:,}` hourly observations across "
        f"`{metadata['n_patients']:,}` unique patients and `{metadata['n_stays']:,}` ICU stays"
    )
    lines.append(
        f"- **Cross-Validation**: `{metadata['n_splits']}`-fold patient-level `GroupKFold` "
        f"grouped strictly by `subject_id`"
    )
    lines.append(
        f"- **Feature Isolation**: `{metadata['n_features']}` physiological and temporal features "
        "(zero ICD diagnosis flags or lookahead leakage)"
    )
    lines.append(f"- **Target Prevalence**: `{metadata['positive_rate_pct']:.2f}%` (`target_deterioration_lead`)")
    lines.append(f"- **Decision Threshold**: `{metadata['threshold']:.2f}`")
    lines.append("")

    lines.append("## 2. 5-Fold GroupKFold Baseline Performance Table")
    lines.append("")
    lines.append("| Model | AUROC (Mean +/- Std) | AUPRC (Mean +/- Std) | Sensitivity | Specificity | F1 Score | Brier Score |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in model_rows:
        lines.append(
            f"| **{r['model']}** | `{r['auroc']:.4f} (+/- {r['auroc_std']:.4f})` | "
            f"`{r['auprc']:.4f} (+/- {r['auprc_std']:.4f})` | `{r['sensitivity']:.4f}` | "
            f"`{r['specificity']:.4f}` | `{r['f1']:.4f}` | `{r['brier']:.4f}` |"
        )
    lines.append("")
    lines.append("---")
    lines.append("*Generated by `scripts/generate_baseline_report.py` for MIMIC-IV Ventilator System.*")
    lines.append("")

    content = "\n".join(lines)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")

    return content


def run_baseline_report(
    cohort_path: Optional[Path] = None,
    output_md: Optional[Path] = None,
    n_splits: int = 5,
    random_state: int = 42,
    threshold: float = 0.5,
    quiet: bool = False,
) -> int:
    """Executes baseline evaluation and exports outputs/baseline_report.md."""
    target_md = Path(output_md) if output_md else (PROJECT_ROOT / DEFAULT_OUTPUT_MD)
    if not target_md.is_absolute():
        target_md = PROJECT_ROOT / target_md

    try:
        resolved_source = resolve_cohort_path(cohort_path=cohort_path)
        model_rows, metadata = evaluate_baseline_models(
            cohort_path=resolved_source,
            n_splits=n_splits,
            random_state=random_state,
            threshold=threshold,
        )
    except Exception as exc:
        print(f"[ERROR] Failed to generate baseline report: {exc}", file=sys.stderr)
        return 1

    if not quiet:
        print(format_terminal_summary(model_rows, metadata))

    generate_markdown_report(model_rows, metadata, output_path=target_md)
    if not quiet:
        print(f"\n[INFO] Baseline report saved cleanly to: {target_md.as_posix()}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 5-fold GroupKFold baseline model performance report."
    )
    parser.add_argument(
        "--cohort-path",
        type=Path,
        default=None,
        help="Path to cohort CSV (defaults to outputs/respiratory_cohort.csv or outputs/processed_mimic_cohort.csv).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Output Markdown path (default: outputs/baseline_report.md).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of GroupKFold splits (default: 5).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold (default: 0.5).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress terminal output.",
    )
    args = parser.parse_args()

    exit_code = run_baseline_report(
        cohort_path=args.cohort_path,
        output_md=args.output_md,
        n_splits=args.n_splits,
        threshold=args.threshold,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
