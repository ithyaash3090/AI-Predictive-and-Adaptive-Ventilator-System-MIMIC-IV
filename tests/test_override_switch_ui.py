"""Unit tests for Week 8 Task 8.10: Interactive clinician override switch UI."""

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = REPO_ROOT / "src" / "web" / "templates" / "dashboard.html"
CSS_PATH = REPO_ROOT / "src" / "web" / "static" / "styles.css"


class TestOverrideSwitchUI(unittest.TestCase):
    """Validates clinician supervision/override switch DOM, ARIA, and CSS rules."""

    def test_override_switch_dom_and_aria_attributes(self):
        """Verifies radiogroup, 3 mode buttons, aria-checked, and preserved action buttons."""
        html = HTML_PATH.read_text(encoding="utf-8")

        self.assertIn('id="clinician-override-switch"', html)
        self.assertIn('role="radiogroup" aria-label="Clinician supervision and override mode"', html)
        self.assertIn('id="override-mode-indicator"', html)

        for btn_id, mode_val, label in (
            ("mode-btn-autonomous", "autonomous", "Autonomous"),
            ("mode-btn-supervised", "supervised", "Supervised"),
            ("mode-btn-manual", "manual", "Manual"),
        ):
            self.assertIn(f'id="{btn_id}"', html)
            self.assertIn(f'data-mode="{mode_val}"', html)
            self.assertIn(label, html)

        self.assertEqual(html.count('role="radio"'), 3)
        self.assertIn('aria-checked="true"', html)
        self.assertIn('aria-checked="false"', html)

        for preserved_id in ("btn-approve", "btn-modify", "btn-override", "btn-autonomous"):
            self.assertIn(f'id="{preserved_id}"', html)

    def test_override_switch_css_tokens_and_focus_visible(self):
        """Verifies matte clinical CSS rules, Manual distinction, :focus-visible, and brace parity."""
        css = CSS_PATH.read_text(encoding="utf-8")
        self.assertEqual(css.count("{"), css.count("}"), "CSS brace mismatch in styles.css")

        for selector in (
            ".override-switch-panel",
            ".override-switch-header",
            ".override-switch-label",
            ".override-segmented-track",
            ".override-segment-btn",
            ".override-segment-btn:hover",
            ".override-segment-btn:focus-visible",
            ".override-segment-btn.is-active",
            ".override-segment-btn.is-manual",
            ".override-segment-btn.is-manual.is-active",
        ):
            self.assertIn(selector, css)

        focus_match = re.search(
            r"\.override-segment-btn:focus-visible\s*\{([^}]*)\}",
            css,
            re.DOTALL,
        )
        self.assertIsNotNone(focus_match)
        self.assertIn("outline:", focus_match.group(1))
        self.assertIn("var(--focus-ring)", focus_match.group(1))

        for token in (
            "var(--bg-primary)",
            "var(--bg-card)",
            "var(--border-subtle)",
            "var(--badge-supervised-bg)",
            "var(--badge-critical-bg)",
            "var(--status-critical)",
        ):
            self.assertIn(token, css)


if __name__ == "__main__":
    unittest.main()
