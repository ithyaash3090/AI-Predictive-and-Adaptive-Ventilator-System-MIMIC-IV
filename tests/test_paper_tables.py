"""
Unit tests for docs/paper_tables.md (Week 10 Task 10.5, Issue #247).
"""

import json
import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_TABLES_PATH = PROJECT_ROOT / "docs" / "paper_tables.md"
FINAL_BENCHMARK_PATH = PROJECT_ROOT / "outputs" / "final_benchmark.md"
SIMULATION_JSON_PATH = PROJECT_ROOT / "outputs" / "simulation_results.json"

EMOJI_PATTERN = re.compile(r"[\U00010000-\U0010ffff]|[\u2600-\u27BF]")


class TestPaperTables(unittest.TestCase):
    """Verifies Section 4 academic paper tables, metric alignment, and zero-emoji compliance."""

    def test_paper_tables_exists_and_zero_emoji(self) -> None:
        self.assertTrue(PAPER_TABLES_PATH.is_file(), "docs/paper_tables.md must exist")
        content = PAPER_TABLES_PATH.read_text(encoding="utf-8")
        self.assertIsNone(EMOJI_PATTERN.search(content))

    def test_required_section4_tables_and_models_present(self) -> None:
        content = PAPER_TABLES_PATH.read_text(encoding="utf-8")
        for section_heading in (
            "Table 4.1: Cohort Demographics",
            "Table 4.2: 5-Fold GroupKFold Model Performance Comparison",
            "Table 4.3: Calibrated Operating Point Metrics",
            "Table 4.4: Early Warning Lead-Time Distribution",
            "Table 4.5: Closed-Loop 24-Hour Acute Lung Injury Simulation Outcomes",
        ):
            self.assertIn(section_heading, content)

        for model_name in ("Logistic Regression (L2)", "Random Forest", "LightGBM", "XGBoost"):
            self.assertIn(model_name, content)
        self.assertIn("+/-", content)

    def test_metrics_align_with_final_benchmark_and_simulation(self) -> None:
        content = PAPER_TABLES_PATH.read_text(encoding="utf-8")
        benchmark_md = FINAL_BENCHMARK_PATH.read_text(encoding="utf-8")

        # Verify key AUROC +/- std values from outputs/final_benchmark.md appear verbatim
        for metric_str in (
            "0.8700 +/- 0.0432",
            "0.9335 +/- 0.0290",
            "0.9315 +/- 0.0204",
            "0.9287 +/- 0.0241",
        ):
            self.assertIn(metric_str, benchmark_md)
            self.assertIn(metric_str, content)

        # Verify simulation outcome values match outputs/simulation_results.json
        sim_data = json.loads(SIMULATION_JSON_PATH.read_text(encoding="utf-8"))
        summary = sim_data["summary"]
        for key in ("min_spo2", "mean_spo2", "max_driving_pressure", "mean_driving_pressure"):
            self.assertIn(str(summary["fixed_strategy"][key]), content)
            self.assertIn(str(summary["adaptive_strategy"][key]), content)


if __name__ == "__main__":
    unittest.main()
