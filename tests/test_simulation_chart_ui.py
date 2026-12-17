"""
Unit tests for Week 9 Task 9.6 (Issue #226): Real-time Chart.js dual-axis
simulation telemetry visualization in src/web/static/dashboard.js.

Assigned to @thiyaasrimatheswaran2087-pixel.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
JS_PATH = PROJECT_ROOT / "src" / "web" / "static" / "dashboard.js"
HTML_PATH = PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html"


def _extract_js_function(source: str, func_name: str) -> str:
    """Extract a top-level JS function block by matching brace depth."""
    match = re.search(rf"(?:async\s+)?function\s+{func_name}\s*\([^)]*\)\s*\{{", source)
    if not match:
        raise AssertionError(f"Function '{func_name}' not found in dashboard.js")
    start = match.start()
    brace_depth = 0
    for idx in range(match.end() - 1, len(source)):
        ch = source[idx]
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth == 0:
                return source[start : idx + 1]
    raise AssertionError(f"Unclosed braces in function '{func_name}'")


class TestSimulationChartUI(unittest.TestCase):
    """Test suite verifying simulation Chart.js dual-axis builders and cleanup."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.js = JS_PATH.read_text(encoding="utf-8")
        cls.html = HTML_PATH.read_text(encoding="utf-8")

    def test_simulation_chart_builders_and_exports_defined(self) -> None:
        """Verify dual-axis simulation builders, cleanup helper, and CommonJS exports."""
        required_functions = (
            "_buildSimulationDualAxisOptions",
            "_extractSimulationLabels",
            "buildSimulationDualAxisConfig",
            "buildSimulationOxygenationChartConfig",
            "buildSimulationPressureChartConfig",
            "cleanupSimulationCharts",
            "renderSimulationCharts",
        )
        for fn_name in required_functions:
            self.assertRegex(self.js, rf"function\s+{fn_name}\s*\(")

        for export_name in (
            "buildSimulationDualAxisConfig",
            "buildSimulationOxygenationChartConfig",
            "buildSimulationPressureChartConfig",
            "cleanupSimulationCharts",
            "renderSimulationCharts",
            "renderSimulationSummary",
            "runLiveSimulation",
        ):
            self.assertIn(export_name, self.js.split("module.exports")[-1])

    def test_dual_axis_setup_and_fixed_vs_adaptive_comparison(self) -> None:
        """Verify SpO2/FiO2 (y) vs PEEP/Driving Pressure (y1) and Fixed vs AI Adaptive labels."""
        options_body = _extract_js_function(self.js, "_buildSimulationDualAxisOptions")
        self.assertIn("responsive: true", options_body)
        self.assertIn("maintainAspectRatio: false", options_body)
        self.assertIn('position: "left"', options_body)
        self.assertIn('position: "right"', options_body)
        self.assertIn("drawOnChartArea: false", options_body)

        dual_body = _extract_js_function(self.js, "buildSimulationDualAxisConfig")
        for expected_label in (
            "AI-Adaptive SpO2 (%)",
            "Fixed Settings SpO2 (%)",
            "AI-Adaptive FiO2 (%)",
            "Fixed Settings FiO2 (%)",
            "AI-Adaptive Driving Pressure (cmH2O)",
            "Fixed Settings Driving Pressure (cmH2O)",
            "AI-Adaptive PEEP (cmH2O)",
            "Fixed Settings PEEP (cmH2O)",
        ):
            self.assertIn(f'label: "{expected_label}"', dual_body)

        self.assertIn('yAxisID: "y"', dual_body)
        self.assertIn('yAxisID: "y1"', dual_body)
        self.assertIn("mapFiniteSeriesValue(", dual_body)
        self.assertIn('"Oxygenation & FiO2 (%)"', dual_body)
        self.assertIn('"PEEP & Driving Pressure (cmH2O)"', dual_body)

        oxy_body = _extract_js_function(self.js, "buildSimulationOxygenationChartConfig")
        self.assertIn('yAxisID: "y"', oxy_body)
        self.assertIn('yAxisID: "y1"', oxy_body)
        self.assertIn("Fixed Settings Arm (SpO2 %)", oxy_body)
        self.assertIn("AI-Adaptive Arm (SpO2 %)", oxy_body)

        pressure_body = _extract_js_function(self.js, "buildSimulationPressureChartConfig")
        self.assertIn('yAxisID: "y"', pressure_body)
        self.assertIn('yAxisID: "y1"', pressure_body)
        self.assertIn("Fixed Settings Driving Pressure", pressure_body)
        self.assertIn("AI-Adaptive Driving Pressure", pressure_body)

    def test_clean_lines_point_radius_zero_and_telemetry_store_cleanup(self) -> None:
        """Verify pointRadius: 0 clean lines, spanGaps, and TelemetryStore cleanup before render."""
        for fn_name in (
            "buildSimulationDualAxisConfig",
            "buildSimulationOxygenationChartConfig",
            "buildSimulationPressureChartConfig",
        ):
            body = _extract_js_function(self.js, fn_name)
            self.assertIn("pointRadius: 0", body)
            self.assertIn("spanGaps: true", body)
            self.assertNotIn("pointRadius: 3", body)

        cleanup_body = _extract_js_function(self.js, "cleanupSimulationCharts")
        self.assertIn("dashboardState.getState().charts", cleanup_body)
        for chart_key in ("simSpo2Chart", "simDpChart", "simDualAxisChart"):
            self.assertIn(chart_key, cleanup_body)
            self.assertIn(f"{chart_key}: null", cleanup_body)
        self.assertIn(".destroy()", cleanup_body)
        self.assertIn("dashboardState.setState(", cleanup_body)

        render_body = _extract_js_function(self.js, "renderSimulationCharts")
        self.assertIn("cleanupSimulationCharts();", render_body)
        self.assertIn("buildSimulationOxygenationChartConfig(data)", render_body)
        self.assertIn("buildSimulationPressureChartConfig(data)", render_body)
        self.assertIn("buildSimulationDualAxisConfig(data)", render_body)
        self.assertIn("dashboardState.setState(", render_body)

    def test_dashboard_canvas_ids_and_js_state_keys_intact(self) -> None:
        """Verify simulation canvas elements and INITIAL_DASHBOARD_STATE keys remain aligned."""
        self.assertIn('id="sim-spo2-chart"', self.html)
        self.assertIn('id="sim-dp-chart"', self.html)
        self.assertIn("simSpo2Chart: null", self.js)
        self.assertIn("simDpChart: null", self.js)
        self.assertIn("simDualAxisChart: null", self.js)


if __name__ == "__main__":
    unittest.main()
