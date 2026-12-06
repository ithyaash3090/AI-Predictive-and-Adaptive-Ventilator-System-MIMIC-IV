"""
ROC Curve and Precision-Recall (PR) Curve Generator Module.

Provides reusable curve computation functions (compute_roc_curve_data,
compute_pr_curve_data), multi-model curve comparison helpers, side-by-side
matplotlib ROC/PR rendering (closing figures via plt.close('all')), and
structured JSON summary export.

Assigned for Week 5 Task 5.1 (Issue #116).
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
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_OUTPUT_PNG = Path("outputs") / "roc_pr_curves.png"
DEFAULT_OUTPUT_JSON = Path("outputs") / "evaluation_curves_summary.json"

DEFAULT_MODEL_COLORS: Tuple[str, ...] = (
    "#1d3557",
    "#2a9d8f",
    "#e76f51",
    "#d90429",
    "#6d597a",
    "#f4a261",
)


def _validate_and_clean_inputs(
    y_true: Any,
    y_score: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Converts y_true and y_score to 1D float/int arrays, dropping NaN/Inf pairs."""
    y_t = np.asarray(y_true, dtype=float).ravel()
    y_s = np.asarray(y_score, dtype=float).ravel()

    if y_t.shape[0] != y_s.shape[0]:
        raise ValueError(
            f"Length mismatch between y_true ({y_t.shape[0]}) and y_score ({y_s.shape[0]})."
        )
    if y_t.shape[0] == 0:
        raise ValueError("Input arrays y_true and y_score must not be empty.")

    valid_mask = np.isfinite(y_t) & np.isfinite(y_s)
    y_t = y_t[valid_mask].astype(int)
    y_s = y_s[valid_mask]

    if y_t.shape[0] == 0:
        raise ValueError("No finite observations remain after filtering NaN/Inf values.")

    return y_t, y_s


def compute_roc_curve_data(
    y_true: Any,
    y_score: Any,
) -> Dict[str, Any]:
    """
    Computes ROC curve coordinates (fpr, tpr, thresholds) and AUROC.
    Handles single-class y_true gracefully by returning auroc=None and warning metadata.
    """
    y_t, y_s = _validate_and_clean_inputs(y_true, y_score)
    unique_classes = np.unique(y_t)
    n_pos = int(np.sum(y_t == 1))
    n_neg = int(np.sum(y_t == 0))

    if len(unique_classes) < 2:
        return {
            "fpr": [0.0, 1.0],
            "tpr": [0.0, 1.0],
            "thresholds": [1.0, 0.0],
            "auroc": None,
            "n_samples": int(len(y_t)),
            "n_positive": n_pos,
            "n_negative": n_neg,
            "single_class": True,
        }

    fpr, tpr, thresholds = roc_curve(y_t, y_s)
    auroc_val = float(roc_auc_score(y_t, y_s))
    # Replace non-finite threshold (e.g. inf on first point) with JSON-safe float
    clean_thresholds = [float(t) if np.isfinite(t) else float(np.max(y_s) + 1.0) for t in thresholds]

    return {
        "fpr": [round(float(x), 6) for x in fpr],
        "tpr": [round(float(x), 6) for x in tpr],
        "thresholds": [round(t, 6) for t in clean_thresholds],
        "auroc": round(auroc_val, 6),
        "n_samples": int(len(y_t)),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "single_class": False,
    }


def compute_pr_curve_data(
    y_true: Any,
    y_score: Any,
) -> Dict[str, Any]:
    """
    Computes Precision-Recall curve coordinates (precision, recall, thresholds)
    and AUPRC (average precision score + trapezoidal PR AUC).
    Handles all-negative or all-positive y_true gracefully.
    """
    y_t, y_s = _validate_and_clean_inputs(y_true, y_score)
    n_samples = int(len(y_t))
    n_pos = int(np.sum(y_t == 1))
    prevalence = float(n_pos / n_samples) if n_samples > 0 else 0.0

    if n_pos == 0:
        return {
            "precision": [1.0, 0.0],
            "recall": [0.0, 1.0],
            "thresholds": [1.0],
            "auprc": 0.0,
            "trapezoidal_auprc": 0.0,
            "baseline_prevalence": round(prevalence, 6),
            "n_samples": n_samples,
            "n_positive": 0,
            "single_class": True,
        }

    if n_pos == n_samples:
        return {
            "precision": [1.0, 1.0],
            "recall": [1.0, 0.0],
            "thresholds": [float(np.min(y_s))],
            "auprc": 1.0,
            "trapezoidal_auprc": 1.0,
            "baseline_prevalence": 1.0,
            "n_samples": n_samples,
            "n_positive": n_pos,
            "single_class": True,
        }

    precision, recall, thresholds = precision_recall_curve(y_t, y_s)
    ap_score = float(average_precision_score(y_t, y_s))
    trap_auprc = float(auc(recall, precision))

    return {
        "precision": [round(float(x), 6) for x in precision],
        "recall": [round(float(x), 6) for x in recall],
        "thresholds": [round(float(t), 6) for t in thresholds],
        "auprc": round(ap_score, 6),
        "trapezoidal_auprc": round(trap_auprc, 6),
        "baseline_prevalence": round(prevalence, 6),
        "n_samples": n_samples,
        "n_positive": n_pos,
        "single_class": False,
    }


def compare_model_curves(
    y_true: Any,
    model_scores: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """
    Computes both ROC and Precision-Recall curve data across multiple models.
    Returns a dictionary keyed by model name.
    """
    if not model_scores:
        raise ValueError("model_scores mapping must contain at least one model.")

    results: Dict[str, Dict[str, Any]] = {}
    for model_name, y_score in model_scores.items():
        roc_data = compute_roc_curve_data(y_true, y_score)
        pr_data = compute_pr_curve_data(y_true, y_score)
        results[str(model_name)] = {
            "roc": roc_data,
            "pr": pr_data,
            "auroc": roc_data["auroc"],
            "auprc": pr_data["auprc"],
            "baseline_prevalence": pr_data["baseline_prevalence"],
        }
    return results


def render_roc_pr_curves(
    comparison_results: Mapping[str, Mapping[str, Any]],
    output_path: Path,
    title: str = "Model Discrimination: ROC & Precision-Recall Curves",
    dpi: int = 300,
) -> Path:
    """
    Renders side-by-side ROC and Precision-Recall curve comparison plots across
    all models in comparison_results and saves to output_path.
    Calls plt.close('all') in finally so figure handles release cleanly.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
        fig.suptitle(title, fontsize=14.5, fontweight="bold")

        # Random classifier reference lines
        ax_roc.plot([0.0, 1.0], [0.0, 1.0], color="#6c757d", linestyle="--", linewidth=1.2, label="Random (AUROC = 0.500)")

        baseline_prev: Optional[float] = None
        for idx, (model_name, res) in enumerate(comparison_results.items()):
            color = DEFAULT_MODEL_COLORS[idx % len(DEFAULT_MODEL_COLORS)]
            roc_d = res["roc"]
            pr_d = res["pr"]

            auroc_val = roc_d["auroc"]
            auroc_lbl = f"{auroc_val:.3f}" if auroc_val is not None else "N/A"
            ax_roc.plot(
                roc_d["fpr"],
                roc_d["tpr"],
                color=color,
                linewidth=2.2,
                label=f"{model_name} (AUROC = {auroc_lbl})",
            )

            auprc_val = pr_d["auprc"]
            auprc_lbl = f"{auprc_val:.3f}" if auprc_val is not None else "N/A"
            ax_pr.plot(
                pr_d["recall"],
                pr_d["precision"],
                color=color,
                linewidth=2.2,
                label=f"{model_name} (AUPRC = {auprc_lbl})",
            )
            if baseline_prev is None:
                baseline_prev = float(pr_d.get("baseline_prevalence", 0.0))

        if baseline_prev is not None:
            ax_pr.axhline(
                baseline_prev,
                color="#6c757d",
                linestyle="--",
                linewidth=1.2,
                label=f"Baseline Prevalence ({baseline_prev:.3f})",
            )

        ax_roc.set_title("Receiver Operating Characteristic (ROC)", fontsize=12.5, fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10.5)
        ax_roc.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10.5)
        ax_roc.set_xlim(-0.02, 1.02)
        ax_roc.set_ylim(-0.02, 1.02)
        ax_roc.grid(True, linestyle="--", alpha=0.45)
        ax_roc.legend(loc="lower right", fontsize=8.8, framealpha=0.92)

        ax_pr.set_title("Precision-Recall (PR) Curve", fontsize=12.5, fontweight="bold")
        ax_pr.set_xlabel("Recall (Sensitivity)", fontsize=10.5)
        ax_pr.set_ylabel("Precision (Positive Predictive Value)", fontsize=10.5)
        ax_pr.set_xlim(-0.02, 1.02)
        ax_pr.set_ylim(-0.02, 1.02)
        ax_pr.grid(True, linestyle="--", alpha=0.45)
        ax_pr.legend(loc="lower left", fontsize=8.8, framealpha=0.92)

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def export_curves_json(
    comparison_results: Mapping[str, Mapping[str, Any]],
    output_path: Path,
    include_curve_points: bool = True,
) -> Path:
    """Exports ROC and PR curve metrics (and optionally curve points) to structured JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {"models": {}}
    for model_name, res in comparison_results.items():
        if include_curve_points:
            payload["models"][model_name] = dict(res)
        else:
            payload["models"][model_name] = {
                "auroc": res["auroc"],
                "auprc": res["auprc"],
                "baseline_prevalence": res["baseline_prevalence"],
                "n_samples": res["roc"]["n_samples"],
                "n_positive": res["roc"]["n_positive"],
            }

    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute ROC & PR curves from a predictions CSV with label and score columns."
    )
    parser.add_argument(
        "--predictions-csv",
        type=Path,
        required=True,
        help="CSV containing ground-truth binary labels and one or more model probability columns.",
    )
    parser.add_argument(
        "--label-col",
        type=str,
        default="target_deterioration_lead",
        help="Ground-truth binary target column name.",
    )
    parser.add_argument(
        "--score-cols",
        nargs="+",
        required=True,
        help="One or more probability score column names to compare.",
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=PROJECT_ROOT / DEFAULT_OUTPUT_PNG,
        help="Output PNG curve comparison path.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROJECT_ROOT / DEFAULT_OUTPUT_JSON,
        help="Output JSON curve summary path.",
    )
    args = parser.parse_args()

    import pandas as pd

    df = pd.read_csv(args.predictions_csv, low_memory=False)
    y_true = df[args.label_col].values
    model_scores = {col: df[col].values for col in args.score_cols}
    comparison = compare_model_curves(y_true, model_scores)

    render_roc_pr_curves(comparison, output_path=args.output_png)
    export_curves_json(comparison, output_path=args.output_json)

    for model_name, res in comparison.items():
        print(f"[INFO] {model_name}: AUROC={res['auroc']} | AUPRC={res['auprc']}")
    sys.exit(0)


if __name__ == "__main__":
    main()
