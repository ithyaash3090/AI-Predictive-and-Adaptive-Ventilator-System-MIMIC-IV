"""Unit tests for Week 10 Task 10.10: Dark-mode typography hierarchy and responsive breakpoints."""

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CSS_PATH = REPO_ROOT / "src" / "web" / "static" / "styles.css"


class TestResponsiveTypographyPolish(unittest.TestCase):
    """Validates clinical dark-mode tokens, font hierarchy, breakpoints, and CSS parity."""

    def setUp(self):
        self.css = CSS_PATH.read_text(encoding="utf-8")

    def test_typography_tokens_and_hierarchy(self):
        """Verifies typography scale tokens, heading rules, and tabular numerals."""
        for token in (
            "--font-main:",
            "--font-mono:",
            "--font-heading:",
            "--font-size-xs:",
            "--font-size-sm:",
            "--font-size-base:",
            "--font-size-lg:",
            "--font-size-xl:",
            "--line-height-tight:",
            "--line-height-base:",
        ):
            self.assertIn(token, self.css)

        self.assertIn("font-variant-numeric: tabular-nums;", self.css)
        self.assertIn("color-scheme: dark;", self.css)

    def test_responsive_breakpoints_and_accessibility_preserved(self):
        """Verifies 1400px, 992px, 768px, and 576px breakpoints, focus-visible, and brace parity."""
        self.assertEqual(self.css.count("{"), self.css.count("}"), "CSS brace mismatch in styles.css")

        for bp in ("1400px", "992px", "768px", "576px"):
            self.assertRegex(self.css, rf"@media\s*\(\s*max-width:\s*{bp}\s*\)")

        self.assertIn(":focus-visible", self.css)
        self.assertIn("@media (prefers-reduced-motion: reduce)", self.css)
        self.assertIn("var(--focus-ring)", self.css)


if __name__ == "__main__":
    unittest.main()
