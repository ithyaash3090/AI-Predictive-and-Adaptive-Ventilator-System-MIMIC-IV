"""
Model Inference Latency Benchmark for Bedside Clinical Deployment.
Measures single-sample and batch inference latency (mean, p95, p99 in ms)
across Logistic Regression, Random Forest, LightGBM, and XGBoost classifiers,
verifies real-time bedside latency stays within the clinical safety budget
(< 50 ms per sample), and exports structured JSON and Markdown reports.

Assigned for Week 7 Task 7.11 (Issue #182) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import (
    LightGBMEstimatorWrapper,
    RespiratoryPredictorSuite,
    TrainingConfig,
    XGBoostEstimatorWrapper,
    build_logistic_baseline,
    build_random_forest_baseline,
)

DEFAULT_COHORT_PATH = Path("outputs") / "processed_mimic_cohort.csv"
DEFAULT_JSON_OUTPUT = Path("outputs") / "latency_benchmark.json"
DEFAULT_MD_OUTPUT = Path("outputs") / "latency_benchmark_report.md"
DEFAULT_BUDGET_MS = 50.0


def measure_inference_latencies(
    predict_fn: Callable[[np.ndarray], Any],
    X_input: np.ndarray,
    n_runs: int = 100,
    n_warmup: int = 10,
) -> Dict[str, float]:
    """
    Measures inference latency statistics (mean, p95, p99, min, max in ms)
    for calling `predict_fn(X_input)` over `n_runs` timed iterations after warmup.
    """
    if n_runs < 1:
        raise ValueError(f"n_runs must be >= 1, got {n_runs}")
    if X_input.ndim != 2 or X_input.shape[0] == 0:
        raise ValueError(f"X_input must be a non-empty 2D array, got shape {X_input.shape}")

    for _ in range(max(0, n_warmup)):
        predict_fn(X_input)

    latencies_ms = np.empty(n_runs, dtype=np.float64)
    for i in range(n_runs):
        t0 = time.perf_counter()
        predict_fn(X_input)
        t1 = time.perf_counter()
        latencies_ms[i] = (t1 - t0) * 1000.0

    n_samples = int(X_input.shape[0])
    mean_ms = float(np.mean(latencies_ms))
    return {
        "n_runs": int(n_runs),
        "batch_size": n_samples,
        "mean_ms": mean_ms,
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "min_ms": float(np.min(latencies_ms)),
        "max_ms": float(np.max(latencies_ms)),
        "per_sample_mean_ms": mean_ms / n_samples,
    }


def check_latency_budget(
    single_sample_stats: Dict[str, float],
    budget_ms: float = DEFAULT_BUDGET_MS,
) -> bool:
    """
    Returns True if single-sample mean and p95 inference latency are strictly
    below `budget_ms` (default < 50.0 ms).
    """
    if budget_ms <= 0.0:
        raise ValueError(f"budget_ms must be > 0, got {budget_ms}")
    return (
        single_sample_stats["mean_ms"] < budget_ms
        and single_sample_stats["p95_ms"] < budget_ms
    )


def build_and_fit_benchmark_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Instantiates and fits Logistic Regression, Random Forest, LightGBM, and XGBoost
    on the provided training matrix.
    """
    models = {
        "Logistic Regression": build_logistic_baseline(random_state=random_state),
        "Random Forest": build_random_forest_baseline(
            n_estimators=100,
            random_state=random_state,
            n_jobs=1,
        ),
        "LightGBM": LightGBMEstimatorWrapper(
            n_estimators=100,
            random_state=random_state,
            n_jobs=1,
        ),
        "XGBoost": XGBoostEstimatorWrapper(
            n_estimators=100,
            random_state=random_state,
            n_jobs=1,
        ),
    }

    for estimator in models.values():
        estimator.fit(X_train, y_train)
    return models


def run_latency_suite(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_batch: Optional[np.ndarray] = None,
    single_runs: int = 100,
    batch_runs: int = 30,
    batch_size: int = 256,
    budget_ms: float = DEFAULT_BUDGET_MS,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Fits all 4 clinical models and benchmarks single-sample and batch inference
    latencies against the clinical safety budget (< 50 ms per sample).
    """
    fitted_models = build_and_fit_benchmark_models(X_train, y_train, random_state=random_state)

    X_single = X_train[:1]
    if X_batch is None:
        eff_batch = min(batch_size, len(X_train))
        X_batch = X_train[:eff_batch]

    results: List[Dict[str, Any]] = []
    all_passed = True

    for model_name, estimator in fitted_models.items():
        single_stats = measure_inference_latencies(
            estimator.predict_proba,
            X_single,
            n_runs=single_runs,
            n_warmup=10,
        )
        batch_stats = measure_inference_latencies(
            estimator.predict_proba,
            X_batch,
            n_runs=batch_runs,
            n_warmup=5,
        )
        within_budget = check_latency_budget(single_stats, budget_ms=budget_ms)
        if not within_budget:
            all_passed = False

        results.append({
            "model": model_name,
            "single_sample": single_stats,
            "batch": batch_stats,
            "budget_ms": float(budget_ms),
            "within_budget": within_budget,
        })

    return {
        "schema_version": "1.0.0",
        "budget_ms": float(budget_ms),
        "n_features": int(X_train.shape[1]),
        "batch_size": int(X_batch.shape[0]),
        "all_within_budget": all_passed,
        "models": results,
    }


def format_latency_markdown(payload: Dict[str, Any]) -> str:
    """
    Formats single-sample and batch latency results into clean Markdown (zero emojis).
    """
    lines: List[str] = [
        "# MIMIC-IV Model Inference Latency Benchmark Report",
        "",
        f"**Clinical Safety Latency Budget**: `< {payload['budget_ms']:.1f} ms` per sample  ",
        f"**Feature Count**: `{payload['n_features']}` | **Batch Size**: `{payload['batch_size']}` samples  ",
        f"**Overall Budget Compliance**: **{'PASS' if payload['all_within_budget'] else 'FAIL'}**",
        "",
        "## Single-Sample & Batch Inference Latency",
        "",
        "| Model | Single Mean (ms) | Single P95 (ms) | Single P99 (ms) | Batch Mean (ms) | Batch Per-Sample (ms) | Budget (<50ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for row in payload["models"]:
        s = row["single_sample"]
        b = row["batch"]
        status = "PASS" if row["within_budget"] else "FAIL"
        lines.append(
            f"| {row['model']} | {s['mean_ms']:.3f} | {s['p95_ms']:.3f} | {s['p99_ms']:.3f} | "
            f"{b['mean_ms']:.3f} | {b['per_sample_mean_ms']:.4f} | **{status}** |"
        )

    lines.append("")
    return "\n".join(lines)


def _load_feature_matrix(cohort_path: Optional[Union[str, Path]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Loads cohort CSV and prepares leakage-free feature matrix via RespiratoryPredictorSuite."""
    path = Path(cohort_path) if cohort_path is not None else DEFAULT_COHORT_PATH
    if not path.is_file():
        rng = np.random.default_rng(42)
        X_syn = rng.normal(size=(300, 20))
        y_syn = (X_syn[:, 0] + 0.5 * X_syn[:, 1] > 0).astype(int)
        return X_syn, y_syn

    df = pd.read_csv(path, low_memory=False)
    suite = RespiratoryPredictorSuite(config=TrainingConfig(random_state=42))
    prepared_df, feature_cols = suite.prepare_features(df)
    X = prepared_df[feature_cols].to_numpy(dtype=np.float64)
    y = pd.to_numeric(df["target_deterioration_lead"], errors="coerce").fillna(0).astype(int).to_numpy()
    return X, y


def run_latency_benchmark_cli(
    cohort_path: Optional[Union[str, Path]] = None,
    json_output: Union[str, Path] = DEFAULT_JSON_OUTPUT,
    md_output: Union[str, Path] = DEFAULT_MD_OUTPUT,
    single_runs: int = 100,
    batch_runs: int = 30,
    budget_ms: float = DEFAULT_BUDGET_MS,
) -> int:
    """
    Executes full latency benchmark, exports JSON and Markdown reports,
    prints summary, and returns exit code 0 if all models pass budget.
    """
    X, y = _load_feature_matrix(cohort_path)
    # Use up to 1,500 rows for fast, representative fitting
    fit_n = min(1500, len(X))
    payload = run_latency_suite(
        X_train=X[:fit_n],
        y_train=y[:fit_n],
        X_batch=X[:min(256, len(X))],
        single_runs=single_runs,
        batch_runs=batch_runs,
        budget_ms=budget_ms,
    )

    j_path = Path(json_output)
    j_path.parent.mkdir(parents=True, exist_ok=True)
    j_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_text = format_latency_markdown(payload)
    m_path = Path(md_output)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(md_text, encoding="utf-8")

    print("")
    print(md_text)
    print(f"Saved JSON latency benchmark to: {j_path}")
    print(f"Saved Markdown report to       : {m_path}")

    return 0 if payload["all_within_budget"] else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark single-sample and batch inference latency across 4 clinical models."
    )
    parser.add_argument("--input", type=str, default=None, help="Optional cohort CSV path.")
    parser.add_argument("--json-output", type=str, default=str(DEFAULT_JSON_OUTPUT), help="JSON output path.")
    parser.add_argument("--md-output", type=str, default=str(DEFAULT_MD_OUTPUT), help="Markdown output path.")
    parser.add_argument("--single-runs", type=int, default=100, help="Timed single-sample runs (default: 100).")
    parser.add_argument("--batch-runs", type=int, default=30, help="Timed batch runs (default: 30).")
    parser.add_argument("--budget-ms", type=float, default=DEFAULT_BUDGET_MS, help="Latency budget in ms (default: 50.0).")
    args = parser.parse_args()

    ret = run_latency_benchmark_cli(
        cohort_path=args.input,
        json_output=args.json_output,
        md_output=args.md_output,
        single_runs=args.single_runs,
        batch_runs=args.batch_runs,
        budget_ms=args.budget_ms,
    )
    sys.exit(ret)


if __name__ == "__main__":
    main()
