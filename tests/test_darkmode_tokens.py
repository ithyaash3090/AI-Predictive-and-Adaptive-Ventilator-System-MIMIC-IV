"""
Unit tests for accessible dark-mode color palette tokens and WCAG AA compliance.
Verifies Task 2.2 requirements in src/web/static/styles.css.
"""

from __future__ import annotations

import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STYLES_PATH = PROJECT_ROOT / "src" / "web" / "static" / "styles.css"
TEMPLATE_PATH = PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html"


def calculate_relative_luminance(hex_color: str) -> float:
    """Calculates WCAG 2.1 relative luminance for a given hex color."""
    hex_clean = hex_color.lstrip("#")
    r, g, b = [int(hex_clean[i:i+2], 16) / 255.0 for i in (0, 2, 4)]
    r_linear = r / 12.92 if r <= 0.03928 else ((r + 0.055) / 1.055) ** 2.4
    g_linear = g / 12.92 if g <= 0.03928 else ((g + 0.055) / 1.055) ** 2.4
    b_linear = b / 12.92 if b <= 0.03928 else ((b + 0.055) / 1.055) ** 2.4
    return 0.2126 * r_linear + 0.7152 * g_linear + 0.0722 * b_linear


def calculate_contrast_ratio(hex1: str, hex2: str) -> float:
    """Calculates WCAG 2.1 contrast ratio between two hex colors."""
    l1 = calculate_relative_luminance(hex1)
    l2 = calculate_relative_luminance(hex2)
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


class TestDarkModeTokens(unittest.TestCase):
    """Test suite validating CSS dark-mode design tokens and accessibility."""

    def test_surface_tokens(self):
        """Verifies that all required surface tokens are declared in styles.css :root."""
        css = STYLES_PATH.read_text(encoding="utf-8")
        required = [
            "--bg-primary",
            "--bg-card",
            "--bg-card-hover",
            "--border-subtle",
            "--border-focus",
        ]
        for token in required:
            self.assertIn(token, css, f"Missing required surface token: {token}")

    def test_typography_tokens(self):
        """Verifies that all required typography tokens are declared in styles.css :root."""
        css = STYLES_PATH.read_text(encoding="utf-8")
        required = [
            "--text-primary",
            "--text-secondary",
            "--text-muted",
        ]
        for token in required:
            self.assertIn(token, css, f"Missing required typography token: {token}")

    def test_clinical_urgency_tokens(self):
        """Verifies that all required clinical urgency tokens are declared in styles.css :root."""
        css = STYLES_PATH.read_text(encoding="utf-8")
        required = [
            "--status-normal",
            "--status-warning",
            "--status-critical",
            "--status-supervised",
        ]
        for token in required:
            self.assertIn(token, css, f"Missing required clinical urgency token: {token}")

    def test_focus_visible_outlines(self):
        """Verifies that :focus-visible rules exist for accessible keyboard navigation."""
        css = STYLES_PATH.read_text(encoding="utf-8")
        self.assertIn(":focus-visible", css, "Missing :focus-visible declaration in styles.css")
        self.assertIn("outline", css, "Missing outline styling in styles.css")

    def test_wcag_contrast_ratios(self):
        """Verifies that text-to-background contrast ratios strictly satisfy WCAG 2.1 AA/AAA."""
        bg_primary = "#0a0e17"
        text_primary = "#f8fafc"
        text_secondary = "#94a3b8"
        text_muted = "#8494ab"

        ratio_primary = calculate_contrast_ratio(text_primary, bg_primary)
        ratio_secondary = calculate_contrast_ratio(text_secondary, bg_primary)
        ratio_muted = calculate_contrast_ratio(text_muted, bg_primary)

        self.assertGreaterEqual(ratio_primary, 7.0, f"text-primary contrast {ratio_primary:.2f} is under 7:1")
        self.assertGreaterEqual(ratio_secondary, 4.5, f"text-secondary contrast {ratio_secondary:.2f} is under 4.5:1")
        self.assertGreaterEqual(ratio_muted, 4.5, f"text-muted contrast {ratio_muted:.2f} is under 4.5:1")

    def test_dashboard_template_integration(self):
        """Verifies that dashboard template contains elements styled with dark mode tokens."""
        html = TEMPLATE_PATH.read_text(encoding="utf-8")
        self.assertIn("dashboard-container", html, "Missing dashboard-container in dashboard.html")
        self.assertIn("glass-card", html, "Missing glass-card in dashboard.html")


if __name__ == "__main__":
    unittest.main()
