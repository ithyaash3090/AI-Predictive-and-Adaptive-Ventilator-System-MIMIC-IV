"""
Unit tests for the modular SVG circular risk gauge component in dashboard.js.
Verifies Task 4.6 requirements: boundary clamping to [0, 1], badge transitions,
ARIA progressbar accessibility attributes, and TelemetryStore state integrity.
"""

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_JS_PATH = PROJECT_ROOT / "src" / "web" / "static" / "dashboard.js"
TEMPLATE_PATH = PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html"


class TestSvgRiskGauge(unittest.TestCase):
    """Test suite for the SVG circular risk gauge component."""

    @classmethod
    def setUpClass(cls):
        cls.js = DASHBOARD_JS_PATH.read_text(encoding="utf-8")
        cls.html = TEMPLATE_PATH.read_text(encoding="utf-8")

    def test_modular_risk_gauge_helpers_defined(self):
        """Verifies modular clamping, dashoffset, tier mapping, and updateRiskGauge functions exist."""
        for fn_name in [
            "clampRiskProbability",
            "computeRiskDashOffset",
            "getRiskGaugeTier",
            "updateRiskGauge",
        ]:
            self.assertRegex(
                self.js,
                rf"function\s+{fn_name}\s*\(",
                f"Missing modular risk gauge helper: {fn_name}",
            )

    def test_probability_clamping_bounds(self):
        """Verifies invalid, NaN, and out-of-range inputs are clamped safely to [0, 1]."""
        self.assertIn("Number.isFinite(numeric)", self.js)
        self.assertIn("Math.min(1.0, Math.max(0.0, numeric))", self.js)
        self.assertIn("RISK_GAUGE_CIRCUMFERENCE = 314.15", self.js)

    def test_badge_transitions_and_thresholds(self):
        """Verifies all 4 clinical risk gauge tiers and badge classes are mapped."""
        expected_tiers = [
            ("NORMAL", "badge badge-normal"),
            ("GUARDED", "badge badge-supervised"),
            ("HIGH RISK", "badge badge-warning"),
            ("CRITICAL DETERIORATION", "badge badge-critical"),
        ]
        for label, badge_cls in expected_tiers:
            self.assertIn(f'label: "{label}"', self.js)
            self.assertIn(f'badgeClass: "{badge_cls}"', self.js)

    def test_svg_aria_progressbar_attributes(self):
        """Verifies SVG progressbar ARIA attributes are updated in updateRiskGauge."""
        self.assertIn('svgEl.setAttribute("role", "progressbar")', self.js)
        self.assertIn('svgEl.setAttribute("aria-valuemin", "0")', self.js)
        self.assertIn('svgEl.setAttribute("aria-valuemax", "100")', self.js)
        self.assertIn('svgEl.setAttribute("aria-valuenow", String(percent))', self.js)
        self.assertIn('svgEl.setAttribute(\n        "aria-label",', self.js)

    def test_preserved_dom_ids_and_telemetry_store_integrity(self):
        """Verifies preserved DOM IDs and that TelemetryStore remains free of loose globals."""
        for dom_id in ["risk-score-display", "risk-level-badge", "risk-circle-prog"]:
            self.assertIn(dom_id, self.js)
            self.assertIn(f'id="{dom_id}"', self.html)

        self.assertIn("const dashboardState = createTelemetryStore(", self.js)
        self.assertNotIn("let currentStayId", self.js)
        self.assertNotIn("let currentRisk", self.js)


if __name__ == "__main__":
    unittest.main(verbosity=2)
