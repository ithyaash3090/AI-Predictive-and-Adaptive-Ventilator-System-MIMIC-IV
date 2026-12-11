"""
Full Cohort Out-of-Fold Prediction Generator.
Executes zero-leakage PatientGroupKFold cross-validation using src/models/trainer.py
pipelines (Logistic Regression, Random Forest, LightGBM, XGBoost), validates
probability bounds [0, 1], row count preservation, and patient grouping integrity,
and persists outputs/processed_cohort_with_predictions.csv.

Assigned for Week 7 Task 7.3 (Issue #174) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import (
    LightGBMEstimatorWrapper,
    PatientGroupKFoldSplitter,
    RespiratoryPredictorSuite,
    TrainingConfig,
    XGBoostEstimatorWrapper,
    build_logistic_baseline,
    build_random_forest_baseline,
    compute_scale_pos_weight,
)

DEFAULT_COHORT_PATH = Path("outputs") / "processed_mimic_cohort.csv"
FALLBACK_COHORT_PATH = Path("outputs") / "respiratory_cohort.csv"
DEFAULT_OUTPUT_CSV = Path("outputs") / "processed_cohort_with_predictions.csv"

MODEL_COLUMN_MAP: Dict[str, str] = {
    "logreg": "predicted_risk_logreg",
    "rf": "predicted_risk_rf",
    "lgbm": "predicted_risk_lgbm",
    "xgb": "predicted_risk_xgb",
}


def resolve_cohort_path(custom_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolves input cohort CSV path with fallback priority."""
    if custom_path is not None:
        p = Path(custom_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified cohort file not found: {custom_path}")

    if DEFAULT_COHORT_PATH.is_file():
        return DEFAULT_COHORT_PATH
    if FALLBACK_COHORT_PATH.is_file():
        return FALLBACK_COHORT_PATH

    raise FileNotFoundError(
        f"Neither {DEFAULT_COHORT_PATH} nor {FALLBACK_COHORT_PATH} was found."
    )


def _instantiate_estimator(model_key: str, y_train: np.ndarray, random_state: int = 42) -> Any:
    """Instantiates a fresh BaseModelEstimator from src/models/trainer.py."""
    if model_key == "logreg":
        return build_logistic_baseline(random_state=random_state)
    if model_key == "rf":
        return build_random_forest_baseline(random_state=random_state)
    if model_key == "lgbm":
        return LightGBMEstimatorWrapper(random_state=random_state, n_estimators=150)
    if model_key == "xgb":
        spw = compute_scale_pos_weight(y_train)
        return XGBoostEstimatorWrapper(
            random_state=random_state,
            n_estimators=150,
            scale_pos_weight=spw,
        )
    raise ValueError(f"Unsupported model key: '{model_key}'. Expected one of {list(MODEL_COLUMN_MAP.keys())}.")


def validate_prediction_dataframe(
    df_orig: pd.DataFrame,
    df_pred: pd.DataFrame,
    prob_columns: Sequence[str],
    group_col: str = "subject_id",
) -> None:
    """
    Validates:
    1. Exact row count preservation (len(df_pred) == len(df_orig)).
    2. Strict [0.0, 1.0] finite probability bounds with zero NaNs.
    3. Patient grouping integrity (each subject_id assigned to exactly 1 CV fold).
    """
    if len(df_pred) != len(df_orig):
        raise ValueError(
            f"Row count mismatch: input had {len(df_orig)} rows, output has {len(df_pred)} rows."
        )

    for col in prob_columns:
        if col not in df_pred.columns:
            raise KeyError(f"Missing expected prediction column: '{col}'")
        vals = pd.to_numeric(df_pred[col], errors="coerce").to_numpy(dtype=np.float64)
        if np.any(np.isnan(vals)):
            raise ValueError(f"Prediction column '{col}' contains {int(np.isnan(vals).sum())} NaN values.")
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Prediction column '{col}' contains non-finite values.")
        if np.any((vals < 0.0) | (vals > 1.0)):
            raise ValueError(
                f"Prediction column '{col}' violates [0, 1] bounds: "
                f"min={float(np.min(vals)):.6f}, max={float(np.max(vals)):.6f}."
            )

    if "cv_fold" in df_pred.columns and group_col in df_pred.columns:
        folds_per_subject = df_pred.groupby(group_col)["cv_fold"].nunique()
        leaky_subjects = folds_per_subject[folds_per_subject > 1]
        if not leaky_subjects.empty:
            raise ValueError(
                f"Patient grouping integrity violated: {len(leaky_subjects)} subject(s) "
                f"appeared in multiple validation folds."
            )


def generate_oof_predictions_dataframe(
    df: pd.DataFrame,
    n_splits: int = 5,
    models: Optional[Sequence[str]] = None,
    target_col: str = "target_deterioration_lead",
    group_col: str = "subject_id",
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Executes zero-leakage PatientGroupKFold out-of-fold prediction generation
    across `df` using src/models/trainer.py pipelines.
    """
    if df.empty:
        raise ValueError("Input cohort DataFrame must not be empty.")
    if group_col not in df.columns:
        raise KeyError(f"Missing required group column: '{group_col}'")
    if target_col not in df.columns:
        raise KeyError(f"Missing required target column: '{target_col}'")

    selected_models = list(models) if models is not None else ["logreg", "rf", "lgbm", "xgb"]
    for m in selected_models:
        if m not in MODEL_COLUMN_MAP:
            raise ValueError(f"Unknown model '{m}'. Available: {list(MODEL_COLUMN_MAP.keys())}")

    n_groups = int(df[group_col].nunique())
    effective_splits = min(n_splits, n_groups)
    if effective_splits < 2:
        raise ValueError(
            f"Need at least 2 distinct '{group_col}' groups for GroupKFold, found {n_groups}."
        )

    config = TrainingConfig(
        n_splits=effective_splits,
        random_state=random_state,
        target_column=target_col,
        group_column=group_col,
    )
    suite = RespiratoryPredictorSuite(config=config)
    prepared_df, feature_cols = suite.prepare_features(df)
    X_all = prepared_df[feature_cols].to_numpy(dtype=np.float64)
    y_all = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int).to_numpy()

    splitter = PatientGroupKFoldSplitter(n_splits=effective_splits, random_state=random_state)
    splits = splitter.split(df, group_col=group_col)

    df_out = df.copy()
    cv_folds = np.full(len(df_out), -1, dtype=int)
    oof_store: Dict[str, np.ndarray] = {
        m: np.full(len(df_out), np.nan, dtype=np.float64) for m in selected_models
    }

    for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
        cv_folds[val_idx] = fold_idx
        X_train, y_train = X_all[train_idx], y_all[train_idx]
        X_val = X_all[val_idx]

        for m in selected_models:
            estimator = _instantiate_estimator(m, y_train=y_train, random_state=random_state)
            estimator.fit(X_train, y_train)
            probs = estimator.predict_proba(X_val)[:, 1]
            oof_store[m][val_idx] = np.clip(probs, 0.0, 1.0)

    df_out["cv_fold"] = cv_folds
    prob_cols: List[str] = []
    for m in selected_models:
        col_name = MODEL_COLUMN_MAP[m]
        df_out[col_name] = oof_store[m]
        prob_cols.append(col_name)

    validate_prediction_dataframe(df, df_out, prob_columns=prob_cols, group_col=group_col)

    summary = {
        "rows": int(len(df_out)),
        "unique_patients": n_groups,
        "unique_stays": int(df_out["stay_id"].nunique()) if "stay_id" in df_out.columns else 0,
        "n_splits": effective_splits,
        "feature_count": len(feature_cols),
        "prediction_columns": prob_cols,
        "mean_probabilities": {c: float(df_out[c].mean()) for c in prob_cols},
    }
    return df_out, summary


def run_generate_predictions(
    cohort_path: Optional[Union[str, Path]] = None,
    output_csv: Optional[Union[str, Path]] = None,
    n_splits: int = 5,
    models: Optional[Sequence[str]] = None,
) -> int:
    """
    Loads cohort CSV, generates zero-leakage GroupKFold OOF predictions,
    validates outputs, saves CSV, and returns exit code 0.
    """
    src_path = resolve_cohort_path(cohort_path)
    df = pd.read_csv(src_path, low_memory=False)

    df_pred, summary = generate_oof_predictions_dataframe(
        df,
        n_splits=n_splits,
        models=models,
    )

    out_path = Path(output_csv) if output_csv is not None else DEFAULT_OUTPUT_CSV
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_pred.to_csv(out_path, index=False)

    print("=" * 78)
    print("MIMIC-IV FULL COHORT OUT-OF-FOLD PREDICTION GENERATION")
    print("=" * 78)
    print(f"Input Cohort       : {src_path}")
    print(f"Output CSV         : {out_path}")
    print(f"Rows Preserved     : {summary['rows']:,}")
    print(f"Patients / Stays   : {summary['unique_patients']} / {summary['unique_stays']}")
    print(f"GroupKFold Splits  : {summary['n_splits']} (Zero Patient Leakage Verified)")
    print(f"Features Used      : {summary['feature_count']}")
    for col, mean_p in summary["mean_probabilities"].items():
        print(f"  {col:<24} mean={mean_p:.4f}")
    print("=" * 78)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate zero-leakage GroupKFold OOF predictions across cohort."
    )
    parser.add_argument("--input", type=str, default=None, help="Input cohort CSV path.")
    parser.add_argument("--output", type=str, default=None, help="Output predictions CSV path.")
    parser.add_argument("--n-splits", type=int, default=5, help="GroupKFold splits (default: 5).")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=list(MODEL_COLUMN_MAP.keys()),
        help="Subset of models to run (default: logreg rf lgbm xgb).",
    )
    args = parser.parse_args()

    ret = run_generate_predictions(
        cohort_path=args.input,
        output_csv=args.output,
        n_splits=args.n_splits,
        models=args.models,
    )
    sys.exit(ret)


if __name__ == "__main__":
    main()
