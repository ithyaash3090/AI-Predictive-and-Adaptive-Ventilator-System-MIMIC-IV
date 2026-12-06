"""
Unit tests for horizontal risk score progress bar and warning threshold styles
in src/web/static/styles.css.
Verifies Task 5.10 requirements: required CSS classes, surface/urgency/transition
tokens, prefers-reduced-motion compliance, and CSS brace parity.
"""

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STYLES_PATH = PROJECT_ROOT / "src" / "web" / "static" / "styles.css"


class TestRiskProgressbarStyles(unittest.TestCase):
    """Test suite for risk score progress bar and threshold marker styles."""

    @classmethod
    def setUpClass(cls):
        cls.css = STYLES_PATH.read_text(encoding="utf-8")

    def test_required_risk_progressbar_classes_defined(self):
        """Verifies all required risk progress bar and level classes exist."""
        required_classes = [
            ".risk-progress-track",
            ".risk-progress-fill",
            ".risk-threshold-marker",
            ".risk-level-normal",
            ".risk-level-guarded",
            ".risk-level-warning",
            ".risk-level-critical",
        ]
        for cls_name in required_classes:
            self.assertIn(cls_name, self.css, f"Missing required CSS class: {cls_name}")

    def test_uses_surface_urgency_and_transition_tokens(self):
        """Verifies progress bar rules leverage existing surface, urgency, and transition tokens."""
        required_tokens = [
            "var(--bg-card)",
            "var(--border-subtle)",
            "var(--status-normal)",
            "var(--status-supervised)",
            "var(--status-warning)",
            "var(--status-critical)",
            "var(--transition-normal)",
        ]
        for token in required_tokens:
            self.assertIn(token, self.css, f"Missing expected token usage: {token}")

    def test_prefers_reduced_motion_compliance(self):
        """Verifies reduced-motion rules disable animations and transitions on risk progress bars."""
        match = re.search(
            r"@media\s*\(\s*prefers-reduced-motion\s*:\s*reduce\s*\)\s*\{([\s\S]*?)\n\}",
            self.css,
        )
        self.assertIsNotNone(match, "Missing @media (prefers-reduced-motion: reduce) block")
        block = match.group(1)
        self.assertIn(".risk-level-critical", block)
        self.assertIn(".risk-progress-fill", block)

    def test_css_brace_parity(self):
        """Verifies styles.css has balanced opening and closing curly braces."""
        open_braces = self.css.count("{")
        close_braces = self.css.count("}")
        self.assertEqual(
            open_braces,
            close_braces,
            f"Unbalanced CSS braces: {open_braces} '{{' vs {close_braces} '}}'",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
