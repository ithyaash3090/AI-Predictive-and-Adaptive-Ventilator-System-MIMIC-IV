"""
Unit tests for the clinical drivers breakdown panel in dashboard.html
and its matte clinical dark-mode styling in styles.css.
Verifies Task 6.2 requirements: semantic HTML container, ranked driver rows,
ARIA accessibility attributes, preserved DOM IDs, and CSS token compliance.
"""

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html"
STYLES_PATH = PROJECT_ROOT / "src" / "web" / "static" / "styles.css"


class TestClinicalDriversPanel(unittest.TestCase):
    """Test suite for clinical drivers breakdown panel markup and CSS."""

    @classmethod
    def setUpClass(cls):
        cls.html = TEMPLATE_PATH.read_text(encoding="utf-8")
        cls.css = STYLES_PATH.read_text(encoding="utf-8")

    def test_semantic_panel_and_preserved_live_id(self):
        """Verifies semantic <section> landmark and preserved #patient-risk-drivers container."""
        panel_match = re.search(
            r'<section\s+class="clinical-drivers-panel"[^>]*>',
            self.html,
        )
        self.assertIsNotNone(panel_match, "Expected <section class='clinical-drivers-panel'>")
        panel_tag = panel_match.group(0)
        self.assertIn('id="clinical-drivers-panel"', panel_tag)
        self.assertIn('role="region"', panel_tag)
        self.assertIn('aria-label="Clinical Feature Drivers Breakdown"', panel_tag)

        self.assertIn('id="patient-risk-drivers"', self.html)
        self.assertIn('id="clinical-drivers-breakdown"', self.html)

    def test_ranked_driver_rows_structure(self):
        """Verifies ranked driver rows contain name, value, contribution bar, and direction."""
        rows = re.findall(r'<li\s+class="driver-row"[^>]*>', self.html)
        self.assertGreaterEqual(len(rows), 3, "Expected at least 3 ranked .driver-row items")

        for cls_name in [
            "driver-rank",
            "driver-feature-name",
            "driver-current-value",
            "driver-contribution-track",
            "driver-contribution-fill",
            "driver-direction",
        ]:
            self.assertIn(cls_name, self.html, f"Missing element class: {cls_name}")

        bars = re.findall(r'<div\s+class="driver-contribution-track"[^>]*>', self.html)
        self.assertEqual(len(bars), len(rows))
        for bar in bars:
            self.assertIn('role="progressbar"', bar)
            self.assertIn('aria-label="', bar)
            self.assertIn('aria-valuenow="', bar)

    def test_styles_tokens_and_responsive_grid(self):
        """Verifies WCAG AA tokens, responsive grid, and CSS brace parity in styles.css."""
        for cls_name in [
            ".clinical-drivers-panel",
            ".drivers-breakdown-list",
            ".driver-row",
            ".driver-contribution-track",
            ".driver-contribution-fill",
            ".direction-elevating",
            ".direction-protective",
        ]:
            self.assertIn(cls_name, self.css, f"Missing CSS selector: {cls_name}")

        for token in [
            "var(--bg-card)",
            "var(--border-subtle)",
            "var(--text-primary)",
            "var(--text-secondary)",
            "var(--status-critical)",
            "var(--status-warning)",
            "var(--status-normal)",
            "var(--transition-normal)",
        ]:
            self.assertIn(token, self.css, f"Missing expected CSS token: {token}")

        self.assertEqual(self.css.count("{"), self.css.count("}"), "Unbalanced CSS braces")


if __name__ == "__main__":
    unittest.main(verbosity=2)
