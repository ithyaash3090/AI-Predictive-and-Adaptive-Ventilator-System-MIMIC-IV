"""
Unit tests for Chart.js multi-parameter longitudinal vitals configuration
in src/web/static/dashboard.js.
Verifies Task 5.6 requirements: buildTimeseriesChartConfig, dual-axis scaling,
null-safe series mapping, responsive options, and TelemetryStore lifecycle
compatibility.
"""

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_JS_PATH = PROJECT_ROOT / "src" / "web" / "static" / "dashboard.js"


class TestChartjsTimeseriesConfig(unittest.TestCase):
    """Test suite for Chart.js multi-parameter timeseries configuration."""

    @classmethod
    def setUpClass(cls):
        cls.js = DASHBOARD_JS_PATH.read_text(encoding="utf-8")

    def test_configuration_builder_and_null_safe_mapper_defined(self):
        """Verifies buildTimeseriesChartConfig and mapFiniteSeriesValue are defined."""
        self.assertRegex(self.js, r"function\s+mapFiniteSeriesValue\s*\(")
        self.assertRegex(self.js, r"function\s+buildTimeseriesChartConfig\s*\(")
        self.assertRegex(self.js, r"function\s+renderChart\s*\(")

    def test_null_safe_series_mapping(self):
        """Verifies null/undefined/non-finite observations map safely to null with spanGaps."""
        self.assertIn("Number.isFinite(numeric)", self.js)
        self.assertIn("Array.isArray(timeseries)", self.js)
        self.assertGreaterEqual(self.js.count("spanGaps: true"), 4)

    def test_dual_axis_scaling_and_datasets(self):
        """Verifies SpO2, FiO2, PEEP, and Driving Pressure datasets and dual y/y1 axes."""
        for label in [
            "SpO2 (%)",
            "FiO2 (%)",
            "PEEP (cmH2O)",
            "Driving Pressure (cmH2O)",
        ]:
            self.assertIn(f'label: "{label}"', self.js)

        self.assertIn('yAxisID: "y"', self.js)
        self.assertIn('yAxisID: "y1"', self.js)
        self.assertIn('text: "Oxygenation (%)"', self.js)
        self.assertIn('text: "Pressures (cmH2O)"', self.js)
        self.assertIn('position: "right"', self.js)

    def test_responsive_options_and_telemetry_store_lifecycle(self):
        """Verifies responsive: true, maintainAspectRatio: false, and TelemetryStore chart updates."""
        match = re.search(
            r"function\s+buildTimeseriesChartConfig\s*\(timeseries\)\s*\{([\s\S]*?)^\}",
            self.js,
            re.MULTILINE,
        )
        self.assertIsNotNone(match, "buildTimeseriesChartConfig not found")
        body = match.group(1)
        self.assertIn("responsive: true", body)
        self.assertIn("maintainAspectRatio: false", body)

        self.assertIn("dashboardState.getState().charts.timeseriesChart", self.js)
        self.assertIn("charts: { timeseriesChart: nextTimeseriesChart }", self.js)


if __name__ == "__main__":
    unittest.main(verbosity=2)
