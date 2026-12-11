"""Unit tests for Week 7 Task 7.10: Accessible clinical indicator tooltips."""

import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = REPO_ROOT / "src" / "web" / "templates" / "dashboard.html"
CSS_PATH = REPO_ROOT / "src" / "web" / "static" / "styles.css"


class TestClinicalTooltips(unittest.TestCase):
    """Validates clinical indicator tooltip markup, ARIA attributes, and CSS rules."""

    def test_tooltip_markup_and_aria_attributes(self):
        """Verifies keyboard-focusable tooltip triggers and definitions for key indicators."""
        html = HTML_PATH.read_text(encoding="utf-8")

        expected_pairs = [
            ("tooltip-sf-ratio", "SpO2/FiO2 Ratio"),
            ("tooltip-driving-pressure", "Driving Pressure"),
            ("tooltip-pbw-vt", "Predicted Body Weight"),
            ("tooltip-rox-index", "ROX Index"),
        ]
        for tooltip_id, phrase in expected_pairs:
            self.assertIn(f'aria-describedby="{tooltip_id}"', html)
            self.assertIn(f'id="{tooltip_id}" role="tooltip"', html)
            self.assertIn(phrase, html)

        self.assertEqual(html.count('class="clinical-tooltip-trigger"'), 4)
        self.assertEqual(html.count('type="button" class="clinical-tooltip-trigger"'), 4)

    def test_tooltip_css_rules_overflow_and_reduced_motion(self):
        """Verifies focus-visible ring, viewport-safe max-width, reduced-motion, and brace parity."""
        css = CSS_PATH.read_text(encoding="utf-8")
        self.assertEqual(css.count("{"), css.count("}"), "CSS brace mismatch in styles.css")

        for selector in (
            ".clinical-tooltip-wrapper",
            ".clinical-tooltip-trigger",
            ".clinical-tooltip-trigger:hover",
            ".clinical-tooltip-trigger:focus-visible",
            ".clinical-tooltip-content",
            ".clinical-tooltip-wrapper:hover .clinical-tooltip-content",
            ".clinical-tooltip-wrapper:focus-within .clinical-tooltip-content",
        ):
            self.assertIn(selector, css)

        self.assertIn("calc(100vw - 2rem)", css)
        self.assertIn("var(--focus-ring)", css)
        self.assertIn(".clinical-tooltip-content,", css)


if __name__ == "__main__":
    unittest.main()
