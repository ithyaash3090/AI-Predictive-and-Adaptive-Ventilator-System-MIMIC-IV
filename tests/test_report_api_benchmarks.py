"""
Unit tests for scripts/report_api_benchmarks.py (Week 10 Task 10.1, Issue #243).
"""

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from report_api_benchmarks import (  # noqa: E402
    compute_latency_stats,
    run_api_benchmarks,
    validate_scenarios_telemetry,
    validate_simulation_telemetry_bounds,
)

EMOJI_PATTERN = re.compile(r"[\U00010000-\U0010ffff]|[\u2600-\u27BF]")


class TestReportApiBenchmarks(unittest.TestCase):
    """Tests FastAPI latency reporting, telemetry bound checks, and zero-emoji export."""

    def test_compute_latency_stats_percentiles(self) -> None:
        stats = compute_latency_stats([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(stats["n_runs"], 5)
        self.assertAlmostEqual(stats["p50_ms"], 3.0, places=3)
        self.assertGreaterEqual(stats["p95_ms"], stats["p50_ms"])
        self.assertGreaterEqual(stats["p99_ms"], stats["p95_ms"])
        self.assertAlmostEqual(stats["min_ms"], 1.0, places=3)
        self.assertAlmostEqual(stats["max_ms"], 5.0, places=3)

    def test_validate_simulation_telemetry_bounds_catches_violation(self) -> None:
        bad_sim = {
            "adaptive_history": [
                {
                    "vitals": {"spo2": 120.0, "pao2": 90.0, "paco2": 40.0, "ph": 7.40, "vt_per_kg_pbw": 6.0},
                    "settings": {"fio2": 0.40, "peep": 8.0},
                }
            ]
        }
        res = validate_simulation_telemetry_bounds(bad_sim, "Invalid SpO2 Case")
        self.assertFalse(res["bounds_passed"])
        self.assertTrue(any("spo2" in v for v in res["violations"]))

    def test_validate_scenarios_telemetry_all_pass(self) -> None:
        checks = validate_scenarios_telemetry()
        self.assertGreaterEqual(len(checks), 4)
        for item in checks:
            self.assertTrue(item["bounds_passed"], f"Bounds failed for {item['scenario']}: {item['violations']}")

    def test_end_to_end_api_benchmarks_and_zero_emoji(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_json = tmp / "api_benchmarks_summary.json"
            out_md = tmp / "api_benchmarks_report.md"
            code = run_api_benchmarks(
                output_json=out_json,
                output_md=out_md,
                n_runs=3,
                n_warmup=1,
                quiet=True,
            )
            self.assertEqual(code, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())

            payload = json.loads(out_json.read_text(encoding="utf-8"))
            endpoint_names = [e["endpoint"] for e in payload["endpoints"]]
            for expected in (
                "GET /api/patients",
                "GET /api/patient/{stay_id}",
                "GET /api/benchmark",
                "POST /api/adaptive/recommend",
                "POST /api/simulation/run",
            ):
                self.assertIn(expected, endpoint_names)
            self.assertTrue(payload["all_endpoints_ok"])
            self.assertTrue(payload["all_telemetry_bounds_passed"])

            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("p50 (ms)", md_text)
            self.assertIn("p95 (ms)", md_text)
            self.assertIn("p99 (ms)", md_text)
            self.assertIsNone(EMOJI_PATTERN.search(md_text))


if __name__ == "__main__":
    unittest.main()
