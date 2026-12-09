"""
Gini & Gain-Based Clinical Feature Importance Extraction and Visualization.

Provides reusable importance extraction and normalization helpers supporting
tree-based models (Gini/impurity for Random Forest, Gain for LightGBM and XGBoost),
plots Top-N horizontal bar rankings to outputs/feature_importance.png (closing
figures cleanly via plt.close('all')), and exports a structured JSON summary.

Assigned for Week 6 Task 6.9 (Issue #162).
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
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import (
    LightGBMEstimatorWrapper,
    RespiratoryPredictorSuite,
    TrainingConfig,
    XGBoostEstimatorWrapper,
    build_random_forest_baseline,
)

DEFAULT_COHORT_CANDIDATES = [
    Path("outputs") / "respiratory_cohort.csv",
    Path("outputs") / "processed_mimic_cohort.csv",
]
DEFAULT_OUTPUT_PNG = Path("outputs") / "feature_importance.png"
DEFAULT_OUTPUT_JSON = Path("outputs") / "feature_importance_summary.json"

MODEL_COLORS = {
    "Random Forest (Gini)": "#2a9d8f",
    "LightGBM (Gain)": "#e76f51",
    "XGBoost (Gain)": "#1d3557",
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


def _unwrap_tree_estimator(model: Any) -> Any:
    """Unwraps custom trainer wrappers and sklearn Pipelines to the underlying tree estimator."""
    curr = model
    if hasattr(curr, "estimator"):
        curr = curr.estimator
    if isinstance(curr, Pipeline):
        curr = curr.steps[-1][1]
    return curr


def extract_tree_importances(
    model: Any,
    feature_names: Sequence[str],
    importance_type: str = "auto",
) -> np.ndarray:
    """
    Extracts raw feature importances from a fitted tree-based model:
    - LightGBM: booster_.feature_importance(importance_type='gain') when gain/auto
    - XGBoost: get_booster().get_score(importance_type='gain') when gain/auto
    - Random Forest / sklearn trees: feature_importances_ (Gini)
    """
    est = _unwrap_tree_estimator(model)
    n_features = len(feature_names)
    if n_features == 0:
        raise ValueError("feature_names must not be empty.")

    cls_name = est.__class__.__name__.lower()

    # LightGBM gain extraction
    if "lgbm" in cls_name and importance_type in ("auto", "gain") and hasattr(est, "booster_"):
        raw = np.asarray(est.booster_.feature_importance(importance_type="gain"), dtype=float)
        if len(raw) == n_features:
            return raw

    # XGBoost gain extraction
    if "xgb" in cls_name and importance_type in ("auto", "gain") and hasattr(est, "get_booster"):
        score_map = est.get_booster().get_score(importance_type="gain")
        raw = np.zeros(n_features, dtype=float)
        for idx, fname in enumerate(feature_names):
            if fname in score_map:
                raw[idx] = float(score_map[fname])
            elif f"f{idx}" in score_map:
                raw[idx] = float(score_map[f"f{idx}"])
        if np.sum(raw) > 0:
            return raw

    # Standard sklearn / Gini feature_importances_
    if hasattr(est, "feature_importances_"):
        raw = np.asarray(est.feature_importances_, dtype=float)
        if len(raw) != n_features:
            raise ValueError(
                f"Feature importance length ({len(raw)}) does not match feature_names ({n_features})."
            )
        return raw

    raise ValueError(f"Estimator {est.__class__.__name__} does not expose tree feature importances.")


def normalize_importances(raw_importances: Sequence[float]) -> np.ndarray:
    """Normalizes non-negative feature importances to sum to 1.0."""
    arr = np.asarray(raw_importances, dtype=float).ravel()
    arr = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    total = float(np.sum(arr))
    if total <= 0.0:
        return np.zeros_like(arr, dtype=float)
    return arr / total


def rank_feature_importances(
    feature_names: Sequence[str],
    raw_importances: Sequence[float],
    top_n: Optional[int] = None,
) -> pd.DataFrame:
    """
    Ranks features descending by normalized importance and returns a DataFrame
    with columns: rank, feature, raw_importance, normalized_importance, importance_pct.
    """
    if len(feature_names) != len(raw_importances):
        raise ValueError("feature_names and raw_importances must have equal length.")

    raw_arr = np.asarray(raw_importances, dtype=float)
    norm_arr = normalize_importances(raw_arr)

    df = pd.DataFrame({
        "feature": list(feature_names),
        "raw_importance": raw_arr,
        "normalized_importance": norm_arr,
        "importance_pct": np.round(norm_arr * 100.0, 2),
    })
    df = df.sort_values(
        by=["normalized_importance", "feature"],
        ascending=[False, True],
    ).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))

    if top_n is not None and top_n > 0:
        df = df.head(int(top_n)).reset_index(drop=True)
    return df


def evaluate_cohort_feature_importances(
    cohort_path: Path,
    top_n: int = 15,
    random_state: int = 42,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, Dict[str, Any]]:
    """
    Fits Random Forest (Gini) and LightGBM/XGBoost (Gain) on physiological and
    temporal cohort features, extracting normalized Top-N rankings.
    """
    df = pd.read_csv(cohort_path, low_memory=False)
    suite = RespiratoryPredictorSuite(
        config=TrainingConfig(
            data_path=str(cohort_path),
            target_column="target_deterioration_lead",
            random_state=random_state,
        )
    )
    prepared_df, feature_cols = suite.prepare_features(df)
    X_raw = prepared_df[feature_cols].to_numpy(dtype=float)
    y = prepared_df["target_deterioration_lead"].to_numpy(dtype=int)

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X_raw)

    models: Dict[str, Tuple[Any, str]] = {
        "Random Forest (Gini)": (
            build_random_forest_baseline(n_estimators=150, max_depth=8, random_state=random_state),
            "gini",
        )
    }

    try:
        lgb_wrap = LightGBMEstimatorWrapper(
            n_estimators=150, max_depth=5, learning_rate=0.05, random_state=random_state
        )
        models["LightGBM (Gain)"] = (lgb_wrap, "gain")
    except ImportError:
        pass

    try:
        xgb_wrap = XGBoostEstimatorWrapper(
            n_estimators=150, max_depth=4, learning_rate=0.05, random_state=random_state
        )
        models["XGBoost (Gain)"] = (xgb_wrap, "gain")
    except ImportError:
        pass

    full_rankings: Dict[str, pd.DataFrame] = {}
    top_rankings: Dict[str, pd.DataFrame] = {}

    for model_label, (wrapper, imp_type) in models.items():
        if model_label == "Random Forest (Gini)":
            wrapper.fit(X_raw, y)
        else:
            wrapper.fit(X_imp, y)
        raw_imp = extract_tree_importances(wrapper, feature_cols, importance_type=imp_type)
        full_df = rank_feature_importances(feature_cols, raw_imp, top_n=None)
        full_rankings[model_label] = full_df
        top_rankings[model_label] = full_df.head(top_n).reset_index(drop=True)

    # Consensus ranking across models using mean normalized importance
    consensus_df = pd.DataFrame({"feature": feature_cols})
    for model_label, full_df in full_rankings.items():
        mapped = full_df.set_index("feature")["normalized_importance"]
        consensus_df[model_label] = consensus_df["feature"].map(mapped).fillna(0.0)
    consensus_df["mean_normalized_importance"] = consensus_df[list(full_rankings.keys())].mean(axis=1)
    consensus_df = consensus_df.sort_values(
        by=["mean_normalized_importance", "feature"],
        ascending=[False, True],
    ).reset_index(drop=True)
    consensus_df.insert(0, "rank", np.arange(1, len(consensus_df) + 1))

    metadata = {
        "cohort_path": cohort_path.as_posix(),
        "n_rows": int(len(prepared_df)),
        "n_features": int(len(feature_cols)),
        "top_n": int(top_n),
        "models_evaluated": list(full_rankings.keys()),
    }
    return top_rankings, consensus_df.head(top_n).reset_index(drop=True), metadata


def render_feature_importance_plot(
    top_rankings: Mapping[str, pd.DataFrame],
    output_path: Path,
    dpi: int = 300,
) -> Path:
    """
    Renders horizontal bar plots of Top-N feature importances for each model
    and saves to output_path, calling plt.close('all') in finally.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        n_models = max(len(top_rankings), 1)
        fig, axes = plt.subplots(1, n_models, figsize=(6.5 * n_models, 7.5), constrained_layout=True)
        axes_list = np.atleast_1d(axes).flatten()

        fig.suptitle(
            "Clinical Feature Importance Rankings: Gini (Random Forest) vs Gain (Boosting)",
            fontsize=14.5,
            fontweight="bold",
        )

        fallback_colors = ["#2a9d8f", "#e76f51", "#1d3557", "#6d597a"]
        for idx, (model_label, df_rank) in enumerate(top_rankings.items()):
            ax = axes_list[idx]
            color = MODEL_COLORS.get(model_label, fallback_colors[idx % len(fallback_colors)])
            plot_df = df_rank.iloc[::-1]  # Highest importance at top

            bars = ax.barh(
                plot_df["feature"],
                plot_df["importance_pct"],
                color=color,
                alpha=0.85,
                edgecolor="#212529",
                linewidth=0.6,
            )

            max_val = float(plot_df["importance_pct"].max()) if not plot_df.empty else 1.0
            ax.set_xlim(0, max_val * 1.22 if max_val > 0 else 1.0)
            for bar, pct in zip(bars, plot_df["importance_pct"]):
                ax.text(
                    bar.get_width() + max_val * 0.02,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{pct:.1f}%",
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    color="#212529",
                )

            ax.set_title(model_label, fontsize=12.5, fontweight="bold")
            ax.set_xlabel("Normalized Importance (%)", fontsize=10.5)
            ax.tick_params(axis="y", labelsize=9.0)
            ax.grid(True, axis="x", linestyle="--", alpha=0.45)

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def export_importance_json(
    top_rankings: Mapping[str, pd.DataFrame],
    consensus_df: pd.DataFrame,
    output_path: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Exports Top-N per-model and consensus feature importance rankings to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "metadata": metadata or {},
        "models": {
            model_label: df_rank.to_dict(orient="records")
            for model_label, df_rank in top_rankings.items()
        },
        "consensus_top_features": consensus_df.to_dict(orient="records"),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def run_feature_importance_analysis(
    cohort_path: Optional[Path] = None,
    output_png: Optional[Path] = None,
    output_json: Optional[Path] = None,
    top_n: int = 15,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Executes tree-based feature importance extraction, plotting, and JSON export."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png

    target_json = Path(output_json) if output_json else (PROJECT_ROOT / DEFAULT_OUTPUT_JSON)
    if not target_json.is_absolute():
        target_json = PROJECT_ROOT / target_json

    try:
        resolved_source = resolve_cohort_path(cohort_path=cohort_path)
        top_rankings, consensus_df, metadata = evaluate_cohort_feature_importances(
            cohort_path=resolved_source,
            top_n=top_n,
        )
    except Exception as exc:
        print(f"[ERROR] Failed to extract feature importances: {exc}", file=sys.stderr)
        return 1

    if not quiet:
        print("=" * 84)
        print("MIMIC-IV TREE-BASED FEATURE IMPORTANCE RANKINGS (GINI & GAIN)")
        print("=" * 84)
        print(f"[*] Cohort Source: {resolved_source.as_posix()} ({metadata['n_rows']:,} rows, {metadata['n_features']} features)")
        print("-" * 84)
        print("TOP CONSENSUS CLINICAL PREDICTORS:")
        for _, row in consensus_df.head(10).iterrows():
            print(f"  {int(row['rank']):>2}. {row['feature']:<30} | Mean Norm Imp: {row['mean_normalized_importance']*100:>5.2f}%")
        print("=" * 84)

    render_feature_importance_plot(top_rankings, output_path=target_png, dpi=dpi)
    export_importance_json(top_rankings, consensus_df, output_path=target_json, metadata=metadata)

    if not quiet:
        print(f"\n[INFO] Feature importance plot saved to: {target_png.as_posix()}")
        print(f"[INFO] Feature importance JSON saved to: {target_json.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract and plot Gini and gain-based feature importance rankings."
    )
    parser.add_argument("--cohort-path", type=Path, default=None, help="Path to cohort CSV.")
    parser.add_argument("--output-png", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--output-json", type=Path, default=None, help="Output JSON summary path.")
    parser.add_argument("--top-n", type=int, default=15, help="Number of top features to display.")
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG DPI.")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    args = parser.parse_args()

    exit_code = run_feature_importance_analysis(
        cohort_path=args.cohort_path,
        output_png=args.output_png,
        output_json=args.output_json,
        top_n=args.top_n,
        dpi=args.dpi,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
