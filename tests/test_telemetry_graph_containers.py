"""
Unit tests for Chart.js telemetry graph placeholder containers in dashboard.html.
Verifies Task 4.2 requirements: preserved canvas DOM IDs, dark-mode glass-card
containers, accessible ARIA region/img roles, aria-label attributes, and
fallback status text.
"""

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html"
STYLES_PATH = PROJECT_ROOT / "src" / "web" / "static" / "styles.css"

CHART_CANVAS_IDS = [
    "patient-timeseries-chart",
    "roc-chart",
    "sim-spo2-chart",
    "sim-dp-chart",
]


class TestTelemetryGraphContainers(unittest.TestCase):
    """Test suite for Chart.js telemetry graph placeholder containers."""

    @classmethod
    def setUpClass(cls):
        cls.html = TEMPLATE_PATH.read_text(encoding="utf-8")
        cls.css = STYLES_PATH.read_text(encoding="utf-8")

    def test_preserved_canvas_ids(self):
        """Verifies all 4 Chart.js canvas IDs are preserved in dashboard.html."""
        for canvas_id in CHART_CANVAS_IDS:
            self.assertIn(f'id="{canvas_id}"', self.html, f"Missing canvas ID: {canvas_id}")

    def test_canvas_aria_and_fallback_text(self):
        """Verifies each canvas has role='img', aria-label, and non-empty fallback text."""
        for canvas_id in CHART_CANVAS_IDS:
            pattern = rf'<canvas\b[^>]*id="{canvas_id}"[^>]*>(.*?)</canvas>'
            match = re.search(pattern, self.html, re.DOTALL)
            self.assertIsNotNone(match, f"Canvas element not found for {canvas_id}")
            attrs = match.group(0)
            fallback = match.group(1).strip()
            self.assertIn('role="img"', attrs, f"Missing role='img' on {canvas_id}")
            self.assertIn('aria-label="', attrs, f"Missing aria-label on {canvas_id}")
            self.assertTrue(len(fallback) > 0, f"Missing fallback status text in {canvas_id}")

    def test_canvas_wrapper_regions_and_glass_card_styling(self):
        """Verifies .canvas-wrapper regions have ARIA attributes and glass-card styling exists."""
        wrappers = re.findall(r'<div\s+class="canvas-wrapper"[^>]*>', self.html)
        self.assertEqual(
            len(wrappers),
            len(CHART_CANVAS_IDS),
            f"Expected {len(CHART_CANVAS_IDS)} .canvas-wrapper containers, found {len(wrappers)}",
        )
        for wrapper in wrappers:
            self.assertIn('role="region"', wrapper, f"Missing role='region' on wrapper: {wrapper}")
            self.assertIn('aria-label="', wrapper, f"Missing aria-label on wrapper: {wrapper}")

        self.assertIn(".glass-card", self.css)
        self.assertIn(".canvas-wrapper", self.css)
        self.assertIn("var(--bg-card)", self.css)


if __name__ == "__main__":
    unittest.main(verbosity=2)
