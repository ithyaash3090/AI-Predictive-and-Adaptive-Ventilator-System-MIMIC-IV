"""
Unit tests for the Performance & Clinical Safety Budget Enforcement suite.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from check_performance_budget import PerformanceBudgetChecker


class TestPerformanceBudget(unittest.TestCase):
    """Test suite for performance, latency, and clinical safety budgets."""

    def setUp(self):
        self.checker = PerformanceBudgetChecker(project_root=PROJECT_ROOT)

    def test_clinical_safety_budget_passes(self):
        """Verifies ARDSNet tidal volume bounds, step limits, and clinician gate."""
        passed = self.checker.check_clinical_safety_budget()
        self.assertTrue(passed, "Clinical safety budget failed under severe test conditions.")

    def test_computational_latency_budget_passes(self):
        """Verifies controller evaluation latency is strictly under 10.0 ms."""
        passed = self.checker.check_computational_latency_budget()
        self.assertTrue(passed, "Controller decision latency exceeded allowable threshold.")

    def test_predictive_metric_budget_passes(self):
        """Verifies model AUROC/AUPRC floors and specificity targets."""
        passed = self.checker.check_predictive_metric_budget()
        self.assertTrue(passed, "Model performance metrics did not meet required floors.")

    def test_storage_and_data_budget_passes(self):
        """Verifies dataset file sizes remain within storage envelope."""
        passed = self.checker.check_storage_and_data_budget()
        self.assertTrue(passed, "Data storage exceeded allowable capacity.")

    def test_format_markdown_table(self):
        """Verifies generation of GitHub-Flavored Markdown summary table."""
        self.checker.run_all()
        table = self.checker.format_markdown_table()
        self.assertIn("| Category | Budget Metric |", table)
        self.assertIn("Clinical Safety", table)
        self.assertIn("`[PASS]`", table)

    def test_run_all_returns_true(self):
        """Verifies run_all executes end-to-end and returns True."""
        result = self.checker.run_all()
        self.assertTrue(result)


if __name__ == "__main__":
    unittest.main()
