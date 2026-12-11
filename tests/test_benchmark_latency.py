"""
Unit tests for model inference latency benchmark.
Verifies scripts/benchmark_latency.py across:
- measure_inference_latencies helper (mean, p95, p99, per_sample_mean_ms)
- check_latency_budget pass and fail assertions
- run_latency_suite across Logistic Regression, Random Forest, LightGBM, and XGBoost
- JSON and Markdown report export via run_latency_benchmark_cli
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from benchmark_latency import (
    check_latency_budget,
    measure_inference_latencies,
    run_latency_benchmark_cli,
    run_latency_suite,
)


class TestBenchmarkLatency(unittest.TestCase):
    """Test suite for scripts/benchmark_latency.py."""

    def test_measure_inference_latencies_and_guards(self):
        """Verify latency statistics keys, ordering (min <= mean <= p95 <= p99 <= max), and guards."""
        X_sample = np.zeros((4, 5), dtype=np.float64)
        stats = measure_inference_latencies(lambda x: x.sum(axis=1), X_sample, n_runs=20, n_warmup=3)

        self.assertEqual(stats["n_runs"], 20)
        self.assertEqual(stats["batch_size"], 4)
        self.assertLessEqual(stats["min_ms"], stats["mean_ms"] + 1e-9)
        self.assertLessEqual(stats["mean_ms"], stats["max_ms"] + 1e-9)
        self.assertLessEqual(stats["p95_ms"], stats["p99_ms"] + 1e-9)
        self.assertAlmostEqual(stats["per_sample_mean_ms"], stats["mean_ms"] / 4.0, places=9)

        with self.assertRaises(ValueError):
            measure_inference_latencies(lambda x: x, X_sample, n_runs=0)
        with self.assertRaises(ValueError):
            measure_inference_latencies(lambda x: x, np.zeros((5,)), n_runs=5)

    def test_check_latency_budget_assertions(self):
        """Verify < 50 ms budget pass and fail assertions."""
        fast_stats = {"mean_ms": 2.1, "p95_ms": 4.5}
        slow_p95_stats = {"mean_ms": 12.0, "p95_ms": 55.0}
        slow_mean_stats = {"mean_ms": 60.0, "p95_ms": 75.0}

        self.assertTrue(check_latency_budget(fast_stats, budget_ms=50.0))
        self.assertFalse(check_latency_budget(slow_p95_stats, budget_ms=50.0))
        self.assertFalse(check_latency_budget(slow_mean_stats, budget_ms=50.0))

        with self.assertRaises(ValueError):
            check_latency_budget(fast_stats, budget_ms=0.0)

    def test_run_latency_suite_and_cli_exports(self):
        """Verify all 4 models benchmark cleanly within budget and export JSON/Markdown."""
        rng = np.random.default_rng(42)
        X_syn = rng.normal(size=(120, 10))
        y_syn = (X_syn[:, 0] + 0.5 * X_syn[:, 1] > 0).astype(int)

        payload = run_latency_suite(
            X_train=X_syn,
            y_train=y_syn,
            single_runs=15,
            batch_runs=5,
            batch_size=32,
            budget_ms=50.0,
        )
        self.assertTrue(payload["all_within_budget"])
        model_names = [m["model"] for m in payload["models"]]
        self.assertEqual(
            model_names,
            ["Logistic Regression", "Random Forest", "LightGBM", "XGBoost"],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            j_out = Path(tmp_dir) / "latency_benchmark.json"
            m_out = Path(tmp_dir) / "latency_benchmark_report.md"
            ret = run_latency_benchmark_cli(
                cohort_path="non_existent_uses_synthetic_fallback.csv",
                json_output=j_out,
                md_output=m_out,
                single_runs=15,
                batch_runs=5,
                budget_ms=50.0,
            )
            self.assertEqual(ret, 0)
            self.assertTrue(j_out.is_file())
            self.assertTrue(m_out.is_file())

            loaded = json.loads(j_out.read_text(encoding="utf-8"))
            self.assertTrue(loaded["all_within_budget"])
            self.assertEqual(len(loaded["models"]), 4)
            md_text = m_out.read_text(encoding="utf-8")
            self.assertIn("# MIMIC-IV Model Inference Latency Benchmark Report", md_text)


if __name__ == "__main__":
    unittest.main()
