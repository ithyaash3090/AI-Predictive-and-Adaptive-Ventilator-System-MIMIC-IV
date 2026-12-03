"""
Unit tests for interactive card hover animations, micro-transitions,
tactile :active states, and prefers-reduced-motion accessibility compliance.
Verifies Task 2.10 requirements in src/web/static/styles.css.
"""

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STYLES_PATH = PROJECT_ROOT / "src" / "web" / "static" / "styles.css"


class TestCardMicroTransitions(unittest.TestCase):
    """Test suite for UI card micro-transitions and reduced-motion accessibility."""

    @classmethod
    def setUpClass(cls):
        cls.css = STYLES_PATH.read_text(encoding="utf-8")

    def test_transition_timing_tokens_in_root(self):
        """Verifies standardized transition timing and elevation tokens exist in :root."""
        required_tokens = [
            "--transition-fast",
            "--transition-normal",
            "--border-hover",
            "--elevation-hover-shadow",
        ]
        for token in required_tokens:
            self.assertIn(token, self.css, f"Missing required transition token: {token}")

    def test_hover_elevation_and_glow_selectors(self):
        """Verifies hover states exist on cards, tiles, nav tabs, and action buttons."""
        hover_selectors = [
            ".glass-card:hover",
            ".telemetry-tile:hover",
            ".nav-tab-btn:hover",
            ".btn-primary:hover",
            ".btn-secondary:hover",
            ".btn-danger:hover",
        ]
        for selector in hover_selectors:
            self.assertIn(selector, self.css, f"Missing hover selector: {selector}")

        self.assertIn("var(--transition-fast)", self.css)
        self.assertIn("var(--transition-normal)", self.css)

    def test_active_pressed_states(self):
        """Verifies tactile :active pressed states for action buttons and tab triggers."""
        active_selectors = [
            ".nav-tab-btn:active",
            ".btn-primary:active",
            ".btn-secondary:active",
            ".btn-danger:active",
        ]
        for selector in active_selectors:
            self.assertIn(selector, self.css, f"Missing :active selector: {selector}")

    def test_prefers_reduced_motion_support(self):
        """Verifies @media (prefers-reduced-motion: reduce) disables animations and transforms."""
        match = re.search(
            r"@media\s*\(\s*prefers-reduced-motion\s*:\s*reduce\s*\)\s*\{([\s\S]*)\}",
            self.css,
        )
        self.assertIsNotNone(match, "Missing @media (prefers-reduced-motion: reduce) block")
        block = match.group(1)
        self.assertIn("transform: none !important;", block)
        self.assertIn("animation: none !important;", block)


if __name__ == "__main__":
    unittest.main(verbosity=2)
