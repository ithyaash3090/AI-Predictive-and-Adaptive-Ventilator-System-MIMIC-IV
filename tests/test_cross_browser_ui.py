"""
Automated cross-browser UI compatibility tests for Chrome, Edge, and Firefox.
Verifies Task 3.10 requirements across dashboard.html, styles.css, dashboard.js,
and docs/cross_browser_ui_verification.md.
"""

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html"
STYLES_PATH = PROJECT_ROOT / "src" / "web" / "static" / "styles.css"
DASHBOARD_JS_PATH = PROJECT_ROOT / "src" / "web" / "static" / "dashboard.js"
REPORT_PATH = PROJECT_ROOT / "docs" / "cross_browser_ui_verification.md"


class TestCrossBrowserUI(unittest.TestCase):
    """Test suite for cross-browser HTML, CSS, and JS compatibility."""

    @classmethod
    def setUpClass(cls):
        cls.html = TEMPLATE_PATH.read_text(encoding="utf-8")
        cls.css = STYLES_PATH.read_text(encoding="utf-8")
        cls.js = DASHBOARD_JS_PATH.read_text(encoding="utf-8")
        cls.report = REPORT_PATH.read_text(encoding="utf-8")

    def test_html5_doctype_and_meta_viewport(self):
        """Verifies HTML5 doctype and responsive viewport meta tag in dashboard.html."""
        self.assertTrue(
            self.html.lstrip().startswith("<!DOCTYPE html>"),
            "dashboard.html must start with <!DOCTYPE html>",
        )
        self.assertIn(
            '<meta name="viewport" content="width=device-width, initial-scale=1.0">',
            self.html,
        )

    def test_backdrop_filter_vendor_prefix_parity(self):
        """Verifies every backdrop-filter declaration is paired with -webkit-backdrop-filter."""
        webkit_matches = re.findall(r"-webkit-backdrop-filter\s*:", self.css)
        standard_matches = re.findall(r"(?<!-webkit-)backdrop-filter\s*:", self.css)
        self.assertGreater(len(standard_matches), 0, "Expected backdrop-filter declarations")
        self.assertEqual(
            len(webkit_matches),
            len(standard_matches),
            "Every backdrop-filter rule must have a matching -webkit-backdrop-filter rule",
        )

    def test_background_clip_and_slider_vendor_prefixes(self):
        """Verifies background-clip parity, range slider thumbs, and dark color-scheme."""
        self.assertIn("-webkit-background-clip: text;", self.css)
        self.assertIn("background-clip: text;", self.css)
        self.assertIn("::-webkit-slider-thumb", self.css)
        self.assertIn("::-moz-range-thumb", self.css)
        self.assertIn("color-scheme: dark;", self.css)

    def test_css_brace_balance(self):
        """Verifies styles.css has balanced opening and closing curly braces."""
        open_braces = self.css.count("{")
        close_braces = self.css.count("}")
        self.assertEqual(
            open_braces,
            close_braces,
            f"Unbalanced CSS braces: {open_braces} '{{' vs {close_braces} '}}'",
        )

    def test_chartjs_responsive_canvas_handling(self):
        """Verifies Chart.js instances configure responsive resizing without fixed aspect ratio."""
        self.assertGreaterEqual(self.js.count("responsive: true"), 4)
        self.assertGreaterEqual(self.js.count("maintainAspectRatio: false"), 4)

    def test_cross_browser_verification_report_coverage(self):
        """Verifies verification report covers Chrome, Edge, Firefox, and all 4 viewports."""
        for browser in ["Chrome", "Edge", "Firefox"]:
            self.assertIn(browser, self.report)
        for viewport in ["1440px", "1024px", "768px", "375px"]:
            self.assertIn(viewport, self.report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
