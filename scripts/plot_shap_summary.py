"""
SHAP Summary Plots for Top Clinical Predictors.

Computes TreeExplainer SHAP values (or native LightGBM/XGBoost exact TreeSHAP
contributions / deterministic permutation fallback if the shap package is
unavailable), ranks top physiological predictors by mean(|SHAP|), renders a
2-panel summary bar + beeswarm plot to outputs/shap_summary.png (closing
figures cleanly via plt.close('all')), and exports structured rankings to
outputs/shap_summary.json.

Assigned for Week 7 Task 7.9 (Issue #180).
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
from sklearn.inspection import permutation_importance

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import (
    LightGBMEstimatorWrapper,
    RespiratoryPredictorSuite,
    TrainingConfig,
)

DEFAULT_COHORT_CANDIDATES = [
    Path("outputs") / "respiratory_cohort.csv",
    Path("outputs") / "processed_mimic_cohort.csv",
]
DEFAULT_OUTPUT_PNG = Path("outputs") / "shap_summary.png"
DEFAULT_OUTPUT_JSON = Path("outputs") / "shap_summary.json"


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


def _unwrap_estimator(estimator: Any) -> Any:
    """Unwraps RespiratoryPredictorSuite wrappers or sklearn Pipelines to the core estimator."""
    core = getattr(estimator, "estimator", estimator)
    if hasattr(core, "named_steps"):
        for step_name in ("classifier", "clf", "model"):
            if step_name in core.named_steps:
                return core.named_steps[step_name]
        return list(core.named_steps.values())[-1]
    return core


def compute_shap_values(
    estimator: Any,
    X: Any,
    y: Optional[Any] = None,
    random_state: int = 42,
) -> Tuple[np.ndarray, str]:
    """
    Computes per-sample, per-feature SHAP values (shape: n_samples x n_features).

    Priority:
    1. shap.TreeExplainer when `shap` package is installed.
    2. Native LightGBM exact TreeSHAP via predict(X, pred_contrib=True).
    3. Native XGBoost exact TreeSHAP via DMatrix pred_contribs=True.
    4. Deterministic permutation-importance-weighted fallback for generic estimators.
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")

    core = _unwrap_estimator(estimator)

    try:
        import shap  # type: ignore

        explainer = shap.TreeExplainer(core)
        raw_shap = explainer.shap_values(X_arr)
        if isinstance(raw_shap, list):
            shap_mat = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=float)
        else:
            shap_arr = np.asarray(raw_shap, dtype=float)
            if shap_arr.ndim == 3:
                shap_mat = shap_arr[:, :, 1] if shap_arr.shape[2] > 1 else shap_arr[:, :, 0]
            else:
                shap_mat = shap_arr
        if shap_mat.shape == X_arr.shape:
            return shap_mat, "shap.TreeExplainer"
    except Exception:
        pass

    cls_name = type(core).__name__.lower()
    if "lgbm" in cls_name or "lightgbm" in cls_name:
        contrib = np.asarray(core.predict(X_arr, pred_contrib=True), dtype=float)
        if contrib.ndim == 2 and contrib.shape[1] == X_arr.shape[1] + 1:
            return contrib[:, :-1], "lightgbm_pred_contrib"

    if "xgb" in cls_name or "xgboost" in cls_name:
        try:
            import xgboost as xgb

            booster = core.get_booster()
            dmat = xgb.DMatrix(X_arr)
            contrib = np.asarray(booster.predict(dmat, pred_contribs=True), dtype=float)
            if contrib.ndim == 2 and contrib.shape[1] == X_arr.shape[1] + 1:
                return contrib[:, :-1], "xgboost_pred_contribs"
        except Exception:
            pass

    # Deterministic fallback: permutation importance (if y provided) or tree feature_importances_
    if y is not None:
        y_arr = np.asarray(y, dtype=int).ravel()
        perm = permutation_importance(
            estimator,
            X_arr,
            y_arr,
            n_repeats=5,
            random_state=random_state,
            scoring="roc_auc" if len(np.unique(y_arr)) == 2 else None,
        )
        weights = np.maximum(np.asarray(perm.importances_mean, dtype=float), 0.0)
    elif hasattr(core, "feature_importances_"):
        weights = np.maximum(np.asarray(core.feature_importances_, dtype=float), 0.0)
    else:
        weights = np.ones(X_arr.shape[1], dtype=float)

    col_means = np.nanmean(X_arr, axis=0)
    col_stds = np.nanstd(X_arr, axis=0)
    col_stds = np.where(col_stds > 1e-12, col_stds, 1.0)
    X_filled = np.where(np.isnan(X_arr), col_means, X_arr)
    z_scores = (X_filled - col_means) / col_stds
    mean_abs_z = np.mean(np.abs(z_scores), axis=0)
    mean_abs_z = np.where(mean_abs_z > 1e-12, mean_abs_z, 1.0)
    shap_fallback = (z_scores / mean_abs_z) * weights
    return shap_fallback, "permutation_fallback"


def rank_shap_predictors(
    shap_matrix: np.ndarray,
    feature_names: Sequence[str],
    top_n: Optional[int] = 15,
) -> List[Dict[str, Any]]:
    """Computes mean(|SHAP|), mean(SHAP), std(SHAP), and share (%) sorted descending."""
    mat = np.asarray(shap_matrix, dtype=float)
    if mat.ndim != 2:
        raise ValueError(f"shap_matrix must be 2D, got shape {mat.shape}")
    if mat.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: shap_matrix has {mat.shape[1]} columns, "
            f"got {len(feature_names)} feature names."
        )

    mean_abs = np.mean(np.abs(mat), axis=0)
    mean_signed = np.mean(mat, axis=0)
    std_signed = np.std(mat, axis=0)
    total = float(np.sum(mean_abs))

    order = np.argsort(-mean_abs, kind="mergesort")
    if top_n is not None and top_n > 0:
        order = order[: int(top_n)]

    rankings: List[Dict[str, Any]] = []
    for rank_idx, col_idx in enumerate(order, start=1):
        val = float(mean_abs[col_idx])
        share = (100.0 * val / total) if total > 0.0 else 0.0
        rankings.append(
            {
                "rank": rank_idx,
                "feature": str(feature_names[col_idx]),
                "mean_abs_shap": round(val, 6),
                "mean_shap": round(float(mean_signed[col_idx]), 6),
                "std_shap": round(float(std_signed[col_idx]), 6),
                "share_pct": round(share, 2),
            }
        )
    return rankings


def render_shap_summary(
    shap_matrix: np.ndarray,
    X: Any,
    feature_names: Sequence[str],
    rankings: Sequence[Mapping[str, Any]],
    output_path: Path,
    method_used: str = "lightgbm_pred_contrib",
    metadata: Optional[Mapping[str, Any]] = None,
    dpi: int = 300,
) -> Path:
    """
    Renders a 2-panel SHAP summary figure (Left: mean(|SHAP|) bar ranking,
    Right: signed SHAP beeswarm colored by normalized feature value) and closes
    all figures cleanly via plt.close('all').
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    X_arr = np.asarray(X, dtype=float)
    shap_arr = np.asarray(shap_matrix, dtype=float)
    name_to_idx = {str(name): idx for idx, name in enumerate(feature_names)}

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, (ax_bar, ax_bee) = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)

        top_features = [r["feature"] for r in rankings]
        top_vals = [float(r["mean_abs_shap"]) for r in rankings]
        y_pos = np.arange(len(top_features))[::-1]

        ax_bar.barh(
            y_pos,
            top_vals,
            color="#1d3557",
            alpha=0.88,
            edgecolor="white",
            height=0.68,
        )
        max_val = max(top_vals) if top_vals else 1.0
        for yp, val, r in zip(y_pos, top_vals, rankings):
            ax_bar.text(
                val + 0.015 * max_val,
                yp,
                f"{val:.4f} ({r['share_pct']:.1f}%)",
                va="center",
                ha="left",
                fontsize=8.5,
                color="#212529",
            )
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(top_features, fontsize=9.5)
        ax_bar.set_xlim(0.0, max_val * 1.28 if max_val > 0 else 1.0)
        ax_bar.set_title("Top Clinical Predictors (mean(|SHAP|))", fontsize=12.5, fontweight="bold")
        ax_bar.set_xlabel("Mean Absolute SHAP Value", fontsize=10.5, fontweight="semibold")
        ax_bar.grid(True, axis="x", linestyle="--", alpha=0.4)

        # Subsample points for clean beeswarm visualization
        n_rows = X_arr.shape[0]
        if n_rows > 1500:
            rng = np.random.default_rng(42)
            sample_idx = rng.choice(n_rows, size=1500, replace=False)
        else:
            sample_idx = np.arange(n_rows)

        rng_jitter = np.random.default_rng(42)
        scatter_handle = None
        for yp, feat in zip(y_pos, top_features):
            col_idx = name_to_idx[feat]
            s_vals = shap_arr[sample_idx, col_idx]
            f_vals = X_arr[sample_idx, col_idx]

            valid = ~np.isnan(f_vals)
            norm_vals = np.full_like(f_vals, 0.5, dtype=float)
            if valid.any():
                vmin = float(np.nanpercentile(f_vals[valid], 2))
                vmax = float(np.nanpercentile(f_vals[valid], 98))
                if vmax > vmin:
                    norm_vals[valid] = np.clip((f_vals[valid] - vmin) / (vmax - vmin), 0.0, 1.0)

            y_jitter = yp + rng_jitter.uniform(-0.22, 0.22, size=len(s_vals))
            scatter_handle = ax_bee.scatter(
                s_vals,
                y_jitter,
                c=norm_vals,
                cmap="coolwarm",
                vmin=0.0,
                vmax=1.0,
                s=14,
                alpha=0.72,
                edgecolors="none",
            )

        ax_bee.axvline(0.0, color="#343a40", linestyle="--", linewidth=1.2, zorder=2)
        ax_bee.set_yticks(y_pos)
        ax_bee.set_yticklabels([""] * len(top_features))
        ax_bee.set_title("SHAP Impact Distribution (Beeswarm)", fontsize=12.5, fontweight="bold")
        ax_bee.set_xlabel("SHAP Value (Impact on Deterioration Log-Odds)", fontsize=10.5, fontweight="semibold")
        ax_bee.grid(True, axis="x", linestyle="--", alpha=0.4)

        if scatter_handle is not None:
            cbar = fig.colorbar(scatter_handle, ax=ax_bee, pad=0.02, aspect=30)
            cbar.set_label("Feature Value (Low -> High)", fontsize=9.5)
            cbar.set_ticks([0.0, 0.5, 1.0])
            cbar.set_ticklabels(["Low", "Mid", "High"])

        title_meta = f" | Rows: {metadata['n_rows']:,}" if metadata and "n_rows" in metadata else ""
        fig.suptitle(
            f"Clinical Predictor SHAP Summary ({method_used}{title_meta})",
            fontsize=13.5,
            fontweight="bold",
        )

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def export_shap_summary_json(
    rankings: Sequence[Mapping[str, Any]],
    method_used: str,
    metadata: Mapping[str, Any],
    output_json: Path,
) -> Path:
    """Exports structured top-predictor SHAP summary JSON."""
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method_used": method_used,
        "metadata": dict(metadata),
        "top_predictors": [dict(r) for r in rankings],
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_json


def run_shap_summary(
    cohort_path: Optional[Path] = None,
    output_png: Optional[Path] = None,
    output_json: Optional[Path] = None,
    top_n: int = 15,
    random_state: int = 42,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Trains LightGBM clinical predictor model, computes SHAP values, and exports PNG + JSON."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    target_json = Path(output_json) if output_json else (PROJECT_ROOT / DEFAULT_OUTPUT_JSON)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png
    if not target_json.is_absolute():
        target_json = PROJECT_ROOT / target_json

    try:
        resolved_source = resolve_cohort_path(cohort_path=cohort_path)
        df = pd.read_csv(resolved_source, low_memory=False)
        suite = RespiratoryPredictorSuite(
            config=TrainingConfig(
                data_path=str(resolved_source),
                target_column="target_deterioration_lead",
                random_state=random_state,
            )
        )
        prepared_df, feature_cols = suite.prepare_features(df)
        X = prepared_df[feature_cols].to_numpy(dtype=float)
        y = prepared_df["target_deterioration_lead"].to_numpy(dtype=int)

        model = LightGBMEstimatorWrapper(random_state=random_state)
        model.fit(X, y)

        shap_matrix, method_used = compute_shap_values(
            estimator=model,
            X=X,
            y=y,
            random_state=random_state,
        )
        rankings = rank_shap_predictors(shap_matrix, feature_cols, top_n=top_n)
    except Exception as exc:
        print(f"[ERROR] Failed to generate SHAP summary: {exc}", file=sys.stderr)
        return 1

    metadata = {
        "n_rows": int(len(prepared_df)),
        "n_patients": int(prepared_df["subject_id"].nunique()) if "subject_id" in prepared_df.columns else 0,
        "n_features": int(len(feature_cols)),
        "top_n": int(len(rankings)),
        "model": "LightGBM",
    }

    render_shap_summary(
        shap_matrix=shap_matrix,
        X=X,
        feature_names=feature_cols,
        rankings=rankings,
        output_path=target_png,
        method_used=method_used,
        metadata=metadata,
        dpi=dpi,
    )
    export_shap_summary_json(
        rankings=rankings,
        method_used=method_used,
        metadata=metadata,
        output_json=target_json,
    )

    if not quiet:
        print("=" * 84)
        print("MIMIC-IV CLINICAL PREDICTOR SHAP SUMMARY")
        print("=" * 84)
        print(f"[*] Cohort Source: {resolved_source.as_posix()}")
        print(f"[*] Method:        {method_used} | Rows: {metadata['n_rows']:,} | Features: {metadata['n_features']}")
        print("-" * 84)
        for r in rankings:
            print(
                f"  {r['rank']:>2}. {r['feature']:<28} | mean(|SHAP|)={r['mean_abs_shap']:.6f} "
                f"| share={r['share_pct']:>5.2f}%"
            )
        print("=" * 84)
        print(f"[INFO] SHAP summary plot saved to: {target_png.as_posix()}")
        print(f"[INFO] SHAP summary JSON saved to: {target_json.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SHAP summary plots for top clinical predictors.")
    parser.add_argument("--cohort-path", type=Path, default=None, help="Path to cohort CSV.")
    parser.add_argument("--output-png", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--output-json", type=Path, default=None, help="Output JSON path.")
    parser.add_argument("--top-n", type=int, default=15, help="Number of top predictors to plot (default: 15).")
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG resolution (default: 300).")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    args = parser.parse_args()

    exit_code = run_shap_summary(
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
