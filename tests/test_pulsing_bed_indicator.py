"""
Unit tests for real-time visual pulsing bed indicator in src/web/static/styles.css (Task 4.10, Issue #103).
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STYLES_PATH = PROJECT_ROOT / "src" / "web" / "static" / "styles.css"


class TestPulsingBedIndicator(unittest.TestCase):
    """Verify urgency pulse classes, token usage, CSS brace balance, and reduced-motion rules."""

    @classmethod
    def setUpClass(cls):
        cls.css = STYLES_PATH.read_text(encoding="utf-8")

    def test_pulse_urgency_selectors_and_keyframes_present(self):
        for selector in (".pulse-indicator", ".pulse-warning", ".pulse-critical"):
            self.assertIn(selector, self.css)
        for keyframe in ("@keyframes pulse", "@keyframes pulseWarning", "@keyframes pulseCriticalIndicator"):
            self.assertIn(keyframe, self.css)
        self.assertIn("var(--status-warning)", self.css)
        self.assertIn("var(--status-critical)", self.css)

    def test_reduced_motion_disables_all_pulse_indicators(self):
        match = re.search(
            r"@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{([\s\S]*)$",
            self.css,
        )
        self.assertIsNotNone(match)
        reduced_block = match.group(1)
        for selector in (".pulse-indicator", ".pulse-warning", ".pulse-critical"):
            self.assertIn(selector, reduced_block)

    def test_css_braces_remain_balanced(self):
        self.assertEqual(self.css.count("{"), self.css.count("}"))


if __name__ == "__main__":
    unittest.main()
