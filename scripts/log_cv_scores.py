"""
Cross-Validation Fold Score Logger Across AUROC, AUPRC, F1, Sensitivity,
Specificity, and Brier Score.
Accepts FoldResult / EvaluationMetrics outputs (from src/models/trainer.py) or
structured metric dicts across one or multiple models, aggregates mean +/- std
across folds, supports side-by-side multi-model comparison, and persists
structured JSON/CSV outputs (e.g. outputs/cv_scores.json) and formatted summaries.

Assigned for Week 6 Task 6.7 (Issue #160) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import EvaluationMetrics, FoldResult

TARGET_METRICS: Tuple[str, ...] = (
    "auroc",
    "auprc",
    "f1",
    "sensitivity",
    "specificity",
    "brier",
)

DEFAULT_JSON_PATH = Path("outputs") / "cv_scores.json"
DEFAULT_CSV_PATH = Path("outputs") / "cv_scores_per_fold.csv"
DEFAULT_BENCHMARK_JSON = Path("outputs") / "benchmark_results.json"
FALLBACK_BENCHMARK_JSON = Path("outputs") / "respiratory_model_performance.json"

FoldInput = Union[FoldResult, EvaluationMetrics, Mapping[str, Any]]


def _extract_fold_entry(
    item: FoldInput,
    default_fold_index: int,
) -> Dict[str, Any]:
    """
    Normalizes a FoldResult, EvaluationMetrics, or dict into a flat per-fold dict.
    """
    if isinstance(item, FoldResult):
        m = item.metrics.to_dict() if hasattr(item.metrics, "to_dict") else dict(item.metrics)
        entry: Dict[str, Any] = {
            "fold_index": int(item.fold_index),
            "train_size": int(len(item.train_indices)),
            "val_size": int(len(item.val_indices)),
            "train_subjects_count": int(len(item.train_subjects)),
            "val_subjects_count": int(len(item.val_subjects)),
        }
    elif isinstance(item, EvaluationMetrics):
        m = item.to_dict()
        entry = {
            "fold_index": int(default_fold_index),
            "train_size": None,
            "val_size": None,
            "train_subjects_count": None,
            "val_subjects_count": None,
        }
    elif isinstance(item, Mapping):
        if "metrics" in item and isinstance(item["metrics"], Mapping):
            m = dict(item["metrics"])
        else:
            m = dict(item)
        entry = {
            "fold_index": int(item.get("fold_index", default_fold_index)),
            "train_size": item.get("train_size"),
            "val_size": item.get("val_size"),
            "train_subjects_count": item.get("train_subjects_count"),
            "val_subjects_count": item.get("val_subjects_count"),
        }
    else:
        raise TypeError(
            f"Unsupported fold input type: {type(item).__name__}. "
            "Expected FoldResult, EvaluationMetrics, or mapping."
        )

    for metric in TARGET_METRICS:
        raw_val = m.get(metric, np.nan)
        val = float(raw_val) if raw_val is not None else float("nan")
        entry[metric] = val if np.isfinite(val) else float("nan")

    return entry


def aggregate_model_cv_scores(
    model_name: str,
    fold_results: Sequence[FoldInput],
) -> Dict[str, Any]:
    """
    Aggregates per-fold metrics and computes mean +/- std (plus min/max) across
    AUROC, AUPRC, F1, Sensitivity, Specificity, and Brier score for one model.
    """
    if not fold_results:
        raise ValueError(f"Model '{model_name}' must have at least one fold result.")

    normalized_folds: List[Dict[str, Any]] = []
    for idx, item in enumerate(fold_results):
        normalized_folds.append(_extract_fold_entry(item, default_fold_index=idx))

    aggregate: Dict[str, Dict[str, Optional[float]]] = {}
    for metric in TARGET_METRICS:
        vals = np.array([f[metric] for f in normalized_folds], dtype=np.float64)
        valid = vals[~np.isnan(vals)]
        if len(valid) == 0:
            aggregate[metric] = {"mean": None, "std": None, "min": None, "max": None}
        elif len(valid) == 1:
            v = float(valid[0])
            aggregate[metric] = {"mean": v, "std": 0.0, "min": v, "max": v}
        else:
            aggregate[metric] = {
                "mean": float(np.mean(valid)),
                "std": float(np.std(valid, ddof=1)),
                "min": float(np.min(valid)),
                "max": float(np.max(valid)),
            }

    # Replace NaN with None for strict JSON serialization
    clean_folds: List[Dict[str, Any]] = []
    for f in normalized_folds:
        cf = dict(f)
        for metric in TARGET_METRICS:
            if cf[metric] is not None and np.isnan(cf[metric]):
                cf[metric] = None
        clean_folds.append(cf)

    return {
        "model": model_name,
        "n_folds": len(clean_folds),
        "aggregate": aggregate,
        "folds": clean_folds,
    }


def build_cv_log_payload(
    model_results: Mapping[str, Sequence[FoldInput]],
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Builds a consistent multi-model CV score log dictionary comparing multiple
    models side-by-side across all 6 target metrics.
    """
    if not model_results:
        raise ValueError("model_results mapping must not be empty.")

    models_section: Dict[str, Any] = {}
    comparison_rows: List[Dict[str, Any]] = []

    for model_name, folds in model_results.items():
        agg_entry = aggregate_model_cv_scores(model_name, folds)
        models_section[model_name] = agg_entry

        comp_row: Dict[str, Any] = {
            "model": model_name,
            "n_folds": agg_entry["n_folds"],
        }
        for metric in TARGET_METRICS:
            m_stats = agg_entry["aggregate"][metric]
            comp_row[f"{metric}_mean"] = m_stats["mean"]
            comp_row[f"{metric}_std"] = m_stats["std"]
        comparison_rows.append(comp_row)

    return {
        "schema_version": "1.0.0",
        "metrics_tracked": list(TARGET_METRICS),
        "models": models_section,
        "comparison": comparison_rows,
        "metadata": metadata or {},
    }


def format_cv_summary(payload: Dict[str, Any]) -> str:
    """
    Formats a side-by-side multi-model CV summary table (mean +/- std) for terminal display.
    """
    lines: List[str] = []
    sep = "=" * 108
    sub = "-" * 108

    lines.append(sep)
    lines.append("MIMIC-IV CROSS-VALIDATION FOLD SCORE SUMMARY (MEAN +/- STD)")
    lines.append(sep)
    lines.append(
        f"{'Model':<22} {'Folds':<6} {'AUROC':<16} {'AUPRC':<16} "
        f"{'F1':<15} {'Sens':<14} {'Spec':<14} {'Brier'}"
    )
    lines.append(sub)

    def fmt(mean_v: Optional[float], std_v: Optional[float]) -> str:
        if mean_v is None:
            return "N/A"
        s = std_v if std_v is not None else 0.0
        return f"{mean_v:.3f}+/-{s:.3f}"

    for row in payload["comparison"]:
        lines.append(
            f"{row['model']:<22} {row['n_folds']:<6} "
            f"{fmt(row['auroc_mean'], row['auroc_std']):<16} "
            f"{fmt(row['auprc_mean'], row['auprc_std']):<16} "
            f"{fmt(row['f1_mean'], row['f1_std']):<15} "
            f"{fmt(row['sensitivity_mean'], row['sensitivity_std']):<14} "
            f"{fmt(row['specificity_mean'], row['specificity_std']):<14} "
            f"{fmt(row['brier_mean'], row['brier_std'])}"
        )

    lines.append(sep)
    return "\n".join(lines)


def save_cv_scores(
    model_results: Mapping[str, Sequence[FoldInput]],
    json_path: Union[str, Path] = DEFAULT_JSON_PATH,
    csv_path: Optional[Union[str, Path]] = DEFAULT_CSV_PATH,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Aggregates fold results across models and persists structured JSON and CSV logs.
    Returns the complete JSON payload.
    """
    payload = build_cv_log_payload(model_results, metadata=metadata)

    j_file = Path(json_path)
    j_file.parent.mkdir(parents=True, exist_ok=True)
    j_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if csv_path is not None:
        flat_rows: List[Dict[str, Any]] = []
        for model_name, section in payload["models"].items():
            for f in section["folds"]:
                row = {"model": model_name}
                row.update(f)
                flat_rows.append(row)
        c_file = Path(csv_path)
        c_file.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(flat_rows).to_csv(c_file, index=False)

    return payload


def _load_from_benchmark_json(benchmark_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """
    Converts aggregate benchmark_results.json entries into a fallback single-entry
    dict when raw FoldResult objects are not supplied via Python API.
    """
    with benchmark_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    models_dict = data.get("models", data)
    converted: Dict[str, List[Dict[str, Any]]] = {}
    for model_name, vals in models_dict.items():
        if isinstance(vals, dict) and "auroc" in vals:
            converted[model_name] = [{"fold_index": 0, "metrics": vals}]
    return converted


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Log and aggregate cross-validation fold scores to JSON/CSV."
    )
    parser.add_argument(
        "--benchmark-json",
        type=str,
        default=str(DEFAULT_BENCHMARK_JSON),
        help="Optional benchmark JSON path to convert when invoked from CLI.",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default=str(DEFAULT_JSON_PATH),
        help="Destination JSON path (default: outputs/cv_scores.json).",
    )
    parser.add_argument(
        "--csv-output",
        type=str,
        default=str(DEFAULT_CSV_PATH),
        help="Destination per-fold CSV path (default: outputs/cv_scores_per_fold.csv).",
    )
    args = parser.parse_args()

    bench_path = Path(args.benchmark_json)
    if not bench_path.is_file() and args.benchmark_json == str(DEFAULT_BENCHMARK_JSON):
        if FALLBACK_BENCHMARK_JSON.is_file():
            bench_path = FALLBACK_BENCHMARK_JSON
    if not bench_path.is_file():
        raise FileNotFoundError(f"Benchmark JSON file not found: {bench_path}")

    model_results = _load_from_benchmark_json(bench_path)
    payload = save_cv_scores(
        model_results,
        json_path=args.json_output,
        csv_path=args.csv_output,
        metadata={"source": str(bench_path)},
    )
    print("")
    print(format_cv_summary(payload))
    print("")
    print(f"Saved CV scores JSON to: {args.json_output}")
    print(f"Saved per-fold CSV to  : {args.csv_output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
