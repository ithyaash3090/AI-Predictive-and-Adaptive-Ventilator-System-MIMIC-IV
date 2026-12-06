"""
Unit tests for SVG Risk Gauge component in src/web/static/dashboard.js (Task 4.6, Issue #99).
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_JS_PATH = PROJECT_ROOT / "src" / "web" / "static" / "dashboard.js"
DASHBOARD_HTML_PATH = PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html"


class TestSvgRiskGauge(unittest.TestCase):
    """Verify boundary clamping, ARIA progressbar updates, and preserved gauge DOM hooks."""

    @classmethod
    def setUpClass(cls):
        cls.js = DASHBOARD_JS_PATH.read_text(encoding="utf-8")
        cls.html = DASHBOARD_HTML_PATH.read_text(encoding="utf-8")

    def test_gauge_html_elements_intact(self):
        for token in (
            'class="risk-circle-wrapper"',
            'id="risk-circle-prog"',
            'id="risk-score-display"',
            'id="risk-level-badge"',
        ):
            self.assertIn(token, self.html)

    def test_update_risk_gauge_clamps_bounds_and_sets_aria(self):
        match = re.search(
            r"function\s+updateRiskGauge\s*\(risk\)\s*\{([\s\S]*?)^\}",
            self.js,
            re.MULTILINE,
        )
        self.assertIsNotNone(match, "updateRiskGauge function not found")
        body = match.group(1)

        self.assertIn("Number.isFinite(", body)
        self.assertIn("Math.min(1.0, Math.max(0.0,", body)
        self.assertIn("clampedRisk", body)
        self.assertIn('setAttribute("role", "progressbar")', body)
        self.assertIn('setAttribute("aria-valuenow"', body)
        self.assertIn('"aria-label"', body)
        for label in ("NORMAL", "GUARDED", "HIGH RISK", "CRITICAL DETERIORATION"):
            self.assertIn(label, body)


if __name__ == "__main__":
    unittest.main()
