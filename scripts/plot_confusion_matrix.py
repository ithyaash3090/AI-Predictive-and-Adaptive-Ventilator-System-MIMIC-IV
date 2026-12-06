"""
Confusion Matrix Heatmap & Threshold Sensitivity Analysis Script.

Computes confusion matrix counts (TP, FP, TN, FN) and clinical classification
metrics (Sensitivity, Specificity, PPV, NPV, F1, Accuracy) at a customizable
probability threshold and across a threshold sweep, renders an annotated 1x2
confusion matrix heatmap + threshold sensitivity curve to
outputs/confusion_matrix.png, and writes a zero-emoji Markdown summary to
outputs/confusion_matrix_report.md.

Assigned for Week 5 Task 5.5 (Issue #120).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_PREDICTIONS_CSV = Path("outputs") / "predicted_respiratory_cohort.csv"
DEFAULT_OUTPUT_PNG = Path("outputs") / "confusion_matrix.png"
DEFAULT_OUTPUT_MD = Path("outputs") / "confusion_matrix_report.md"

DEFAULT_SWEEP_THRESHOLDS: Tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def _clean_binary_and_scores(
    y_true: Any,
    y_score: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Converts y_true and y_score to clean 1D arrays, dropping NaN/Inf pairs."""
    y_t = np.asarray(y_true, dtype=float).ravel()
    y_s = np.asarray(y_score, dtype=float).ravel()

    if y_t.shape[0] != y_s.shape[0]:
        raise ValueError(
            f"Length mismatch between y_true ({y_t.shape[0]}) and y_score ({y_s.shape[0]})."
        )
    if y_t.shape[0] == 0:
        raise ValueError("Input arrays y_true and y_score must not be empty.")

    mask = np.isfinite(y_t) & np.isfinite(y_s)
    y_t = y_t[mask].astype(int)
    y_s = y_s[mask]

    if y_t.shape[0] == 0:
        raise ValueError("No finite observations remain after filtering NaN/Inf values.")
    return y_t, y_s


def compute_confusion_metrics(
    y_true: Any,
    y_score: Any,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Computes TP, FP, TN, FN, Sensitivity, Specificity, PPV, NPV, F1, and Accuracy
    at the specified probability threshold.
    """
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")

    y_t, y_s = _clean_binary_and_scores(y_true, y_score)
    y_pred = (y_s >= float(threshold)).astype(int)

    tp = int(np.sum((y_t == 1) & (y_pred == 1)))
    fp = int(np.sum((y_t == 0) & (y_pred == 1)))
    tn = int(np.sum((y_t == 0) & (y_pred == 0)))
    fn = int(np.sum((y_t == 1) & (y_pred == 0)))
    total = tp + fp + tn + fn

    sensitivity = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    ppv = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    npv = (tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    accuracy = ((tp + tn) / total) if total > 0 else 0.0
    f1 = ((2.0 * tp) / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "n_samples": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "ppv": round(ppv, 4),
        "npv": round(npv, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


def compute_threshold_sweep(
    y_true: Any,
    y_score: Any,
    thresholds: Sequence[float] = DEFAULT_SWEEP_THRESHOLDS,
) -> pd.DataFrame:
    """Computes confusion matrix metrics across a sequence of probability thresholds."""
    rows = [compute_confusion_metrics(y_true, y_score, threshold=t) for t in thresholds]
    return pd.DataFrame(rows)


def render_confusion_matrix_figure(
    metrics: Dict[str, Any],
    sweep_df: pd.DataFrame,
    output_path: Path,
    dpi: int = 300,
) -> Path:
    """
    Renders a 1x2 figure with:
    1) Annotated 2x2 confusion matrix heatmap at the chosen threshold
    2) Threshold sensitivity sweep curves (Sensitivity, Specificity, PPV, F1)
    Calls plt.close('all') in finally to release file handles cleanly.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, (ax_cm, ax_sweep) = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
        fig.suptitle(
            f"Clinical Deterioration Classification: Confusion Matrix & Threshold Sensitivity (Threshold = {metrics['threshold']:.2f})",
            fontsize=14,
            fontweight="bold",
        )

        # Panel 1: 2x2 Confusion Matrix Heatmap
        matrix = np.array([
            [metrics["tn"], metrics["fp"]],
            [metrics["fn"], metrics["tp"]],
        ], dtype=float)
        cell_labels = [
            ["TN", "FP"],
            ["FN", "TP"],
        ]

        im = ax_cm.imshow(matrix, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

        total = max(int(metrics["n_samples"]), 1)
        thresh_color = matrix.max() / 2.0 if matrix.max() > 0 else 0.0
        for i in range(2):
            for j in range(2):
                val = int(matrix[i, j])
                pct = val / total * 100.0
                text_color = "white" if matrix[i, j] > thresh_color else "#1d3557"
                ax_cm.text(
                    j,
                    i,
                    f"{cell_labels[i][j]}\n{val:,}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=11.5,
                    fontweight="bold",
                    color=text_color,
                )

        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Predicted Negative (0)", "Predicted Positive (1)"], fontsize=10)
        ax_cm.set_yticklabels(["Actual Negative (0)", "Actual Positive (1)"], fontsize=10)
        ax_cm.set_title(
            f"Confusion Matrix (Sens={metrics['sensitivity']:.3f}, Spec={metrics['specificity']:.3f}, PPV={metrics['ppv']:.3f})",
            fontsize=11.5,
            fontweight="bold",
        )
        ax_cm.grid(False)

        # Panel 2: Threshold Sensitivity Sweep
        if not sweep_df.empty:
            t_vals = sweep_df["threshold"].values
            ax_sweep.plot(t_vals, sweep_df["sensitivity"], marker="o", linewidth=2.0, color="#d90429", label="Sensitivity (Recall)")
            ax_sweep.plot(t_vals, sweep_df["specificity"], marker="s", linewidth=2.0, color="#2a9d8f", label="Specificity")
            ax_sweep.plot(t_vals, sweep_df["ppv"], marker="^", linewidth=2.0, color="#457b9d", label="PPV (Precision)")
            ax_sweep.plot(t_vals, sweep_df["f1"], marker="D", linewidth=1.8, linestyle="--", color="#6d597a", label="F1 Score")

        ax_sweep.axvline(
            float(metrics["threshold"]),
            color="#212529",
            linestyle=":",
            linewidth=1.8,
            label=f"Selected Threshold ({metrics['threshold']:.2f})",
        )
        ax_sweep.set_title("Threshold Sensitivity Analysis", fontsize=11.5, fontweight="bold")
        ax_sweep.set_xlabel("Classification Probability Threshold", fontsize=10.5)
        ax_sweep.set_ylabel("Metric Score", fontsize=10.5)
        ax_sweep.set_ylim(-0.03, 1.05)
        ax_sweep.grid(True, linestyle="--", alpha=0.45)
        ax_sweep.legend(loc="best", fontsize=8.8, framealpha=0.92)

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def format_terminal_summary(
    metrics: Dict[str, Any],
    sweep_df: pd.DataFrame,
    source_path: Optional[Path] = None,
) -> str:
    """Formats confusion matrix counts and threshold sweep summary for stdout."""
    lines: List[str] = []
    lines.append("=" * 88)
    lines.append("MIMIC-IV CONFUSION MATRIX & THRESHOLD SENSITIVITY SUMMARY")
    lines.append("Week 5 Task 5.5: Customizable Threshold Classification Evaluation")
    lines.append("=" * 88)
    if source_path is not None:
        lines.append(f"[*] Predictions Source:  {source_path.as_posix()}")
    lines.append(f"[*] Active Threshold:    {metrics['threshold']:.2f} (N = {metrics['n_samples']:,})")
    lines.append(
        f"[*] Counts:              TP={metrics['tp']:,} | FP={metrics['fp']:,} | "
        f"TN={metrics['tn']:,} | FN={metrics['fn']:,}"
    )
    lines.append(
        f"[*] Clinical Metrics:    Sens={metrics['sensitivity']:.4f} | Spec={metrics['specificity']:.4f} | "
        f"PPV={metrics['ppv']:.4f} | NPV={metrics['npv']:.4f} | F1={metrics['f1']:.4f}"
    )
    lines.append("-" * 88)
    lines.append(
        f"{'Thresh':>7} {'TP':>7} {'FP':>7} {'TN':>7} {'FN':>7} "
        f"{'Sens':>8} {'Spec':>8} {'PPV':>8} {'F1':>8}"
    )
    lines.append("-" * 88)

    for _, row in sweep_df.iterrows():
        lines.append(
            f"{row['threshold']:>7.2f} "
            f"{int(row['tp']):>7,} {int(row['fp']):>7,} {int(row['tn']):>7,} {int(row['fn']):>7,} "
            f"{row['sensitivity']:>8.4f} {row['specificity']:>8.4f} {row['ppv']:>8.4f} {row['f1']:>8.4f}"
        )

    lines.append("=" * 88)
    return "\n".join(lines)


def generate_markdown_report(
    metrics: Dict[str, Any],
    sweep_df: pd.DataFrame,
    source_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> str:
    """Generates a zero-emoji Markdown confusion matrix and threshold sweep report."""
    lines: List[str] = []
    lines.append("# Confusion Matrix & Threshold Sensitivity Report")
    lines.append("")
    lines.append("> **Week 5 Task 5.5 Deliverable** | Issue: `#120`")
    lines.append("")
    if source_path is not None:
        lines.append(f"- **Predictions Source**: `{source_path.as_posix()}`")
    lines.append(f"- **Evaluated Samples**: `{metrics['n_samples']:,}`")
    lines.append(f"- **Selected Probability Threshold**: `{metrics['threshold']:.2f}`")
    lines.append("")

    lines.append("## 1. Confusion Matrix Summary at Active Threshold")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| **True Positives (TP)** | `{metrics['tp']:,}` |")
    lines.append(f"| **False Positives (FP)** | `{metrics['fp']:,}` |")
    lines.append(f"| **True Negatives (TN)** | `{metrics['tn']:,}` |")
    lines.append(f"| **False Negatives (FN)** | `{metrics['fn']:,}` |")
    lines.append(f"| **Sensitivity (Recall)** | `{metrics['sensitivity']:.4f}` |")
    lines.append(f"| **Specificity** | `{metrics['specificity']:.4f}` |")
    lines.append(f"| **Positive Predictive Value (PPV)** | `{metrics['ppv']:.4f}` |")
    lines.append(f"| **Negative Predictive Value (NPV)** | `{metrics['npv']:.4f}` |")
    lines.append(f"| **F1 Score** | `{metrics['f1']:.4f}` |")
    lines.append(f"| **Accuracy** | `{metrics['accuracy']:.4f}` |")
    lines.append("")

    lines.append("## 2. Threshold Sensitivity Sweep")
    lines.append("")
    lines.append("| Threshold | TP | FP | TN | FN | Sensitivity | Specificity | PPV | F1 |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, row in sweep_df.iterrows():
        lines.append(
            f"| `{row['threshold']:.2f}` | {int(row['tp']):,} | {int(row['fp']):,} | "
            f"{int(row['tn']):,} | {int(row['fn']):,} | {row['sensitivity']:.4f} | "
            f"{row['specificity']:.4f} | {row['ppv']:.4f} | {row['f1']:.4f} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("*Generated by `scripts/plot_confusion_matrix.py` for MIMIC-IV Ventilator System.*")
    lines.append("")

    content = "\n".join(lines)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")

    return content


def run_confusion_matrix_analysis(
    predictions_csv: Optional[Path] = None,
    label_col: str = "gt_is_respiratory",
    score_col: str = "pred_respiratory_prob",
    threshold: float = 0.5,
    sweep_thresholds: Sequence[float] = DEFAULT_SWEEP_THRESHOLDS,
    output_png: Optional[Path] = None,
    output_md: Optional[Path] = None,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Executes confusion matrix calculation, threshold sweep, plotting, and reporting."""
    source_path = Path(predictions_csv) if predictions_csv else (PROJECT_ROOT / DEFAULT_PREDICTIONS_CSV)
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path

    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png

    target_md = Path(output_md) if output_md else (PROJECT_ROOT / DEFAULT_OUTPUT_MD)
    if not target_md.is_absolute():
        target_md = PROJECT_ROOT / target_md

    try:
        if not source_path.is_file():
            raise FileNotFoundError(f"Predictions CSV not found: {source_path}")
        df = pd.read_csv(source_path, low_memory=False)
        if label_col not in df.columns or score_col not in df.columns:
            raise KeyError(f"Columns '{label_col}' and '{score_col}' must exist in {source_path}")

        y_true = df[label_col].values
        y_score = df[score_col].values
        metrics = compute_confusion_metrics(y_true, y_score, threshold=threshold)
        sweep_df = compute_threshold_sweep(y_true, y_score, thresholds=sweep_thresholds)
    except Exception as exc:
        print(f"[ERROR] Failed to compute confusion matrix: {exc}", file=sys.stderr)
        return 1

    if not quiet:
        print(format_terminal_summary(metrics, sweep_df, source_path=source_path))

    render_confusion_matrix_figure(metrics, sweep_df, output_path=target_png, dpi=dpi)
    generate_markdown_report(metrics, sweep_df, source_path=source_path, output_path=target_md)

    if not quiet:
        print(f"\n[INFO] Confusion matrix plot saved cleanly to: {target_png.as_posix()}")
        print(f"[INFO] Confusion matrix report saved cleanly to: {target_md.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot annotated confusion matrix heatmap and threshold sensitivity summary."
    )
    parser.add_argument(
        "--predictions-csv",
        type=Path,
        default=None,
        help="Path to predictions CSV (default: outputs/predicted_respiratory_cohort.csv).",
    )
    parser.add_argument(
        "--label-col",
        type=str,
        default="gt_is_respiratory",
        help="Ground-truth binary label column name (default: gt_is_respiratory).",
    )
    parser.add_argument(
        "--score-col",
        type=str,
        default="pred_respiratory_prob",
        help="Predicted probability column name (default: pred_respiratory_prob).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification probability threshold in [0.0, 1.0] (default: 0.5).",
    )
    parser.add_argument(
        "--sweep",
        type=float,
        nargs="+",
        default=list(DEFAULT_SWEEP_THRESHOLDS),
        help="List of probability thresholds for sensitivity sweep.",
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=None,
        help="Output PNG path (default: outputs/confusion_matrix.png).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Output Markdown report path (default: outputs/confusion_matrix_report.md).",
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

    exit_code = run_confusion_matrix_analysis(
        predictions_csv=args.predictions_csv,
        label_col=args.label_col,
        score_col=args.score_col,
        threshold=args.threshold,
        sweep_thresholds=args.sweep,
        output_png=args.output_png,
        output_md=args.output_md,
        dpi=args.dpi,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
