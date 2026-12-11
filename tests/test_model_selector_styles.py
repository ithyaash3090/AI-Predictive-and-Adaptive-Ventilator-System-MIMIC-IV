"""Unit tests for Week 6 Task 6.10: Comparative model selector dropdown markup and styles."""

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = REPO_ROOT / "src" / "web" / "templates" / "dashboard.html"
CSS_PATH = REPO_ROOT / "src" / "web" / "static" / "styles.css"


class TestModelSelectorStyles(unittest.TestCase):
    """Validates comparative model selector dropdown HTML, CSS tokens, and accessibility."""

    def test_html_model_selector_presence_and_options(self):
        """Verifies accessible label, select dropdown, model options, and preserved nav tabs."""
        html = HTML_PATH.read_text(encoding="utf-8")

        self.assertIn('class="model-selector-group"', html)
        self.assertIn('for="model-selector-dropdown"', html)
        self.assertIn('id="model-selector-dropdown"', html)
        self.assertIn('class="model-selector-dropdown"', html)
        self.assertIn('aria-label="Select comparative prediction model"', html)

        for model_name in ("Logistic Regression", "Random Forest", "LightGBM", "XGBoost"):
            self.assertIn(f'value="{model_name}"', html)
            self.assertIn(f">{model_name}<", html)

        for tab_id in (
            "tab-btn-monitor",
            "tab-btn-benchmark",
            "tab-btn-simulator",
            "tab-btn-safety",
            "tab-btn-screening",
        ):
            self.assertIn(f'id="{tab_id}"', html)

    def test_css_rules_tokens_and_brace_parity(self):
        """Verifies matte clinical CSS rules, tokens, responsive alignment, and brace parity."""
        css = CSS_PATH.read_text(encoding="utf-8")

        self.assertEqual(css.count("{"), css.count("}"), "CSS brace mismatch in styles.css")

        for selector in (
            ".model-selector-group",
            ".model-selector-label",
            ".model-selector-dropdown",
            ".model-selector-dropdown:hover",
            ".model-selector-dropdown:focus-visible",
            ".model-selector-dropdown option",
        ):
            self.assertIn(selector, css)

        for token in (
            "var(--bg-primary)",
            "var(--bg-card)",
            "var(--border-subtle)",
            "var(--text-primary)",
            "var(--text-secondary)",
            "var(--accent-cyan)",
            "var(--focus-ring)",
        ):
            self.assertIn(token, css)

    def test_focus_visible_accessibility_ring(self):
        """Verifies :focus-visible ring defines outline and box-shadow for keyboard navigation."""
        css = CSS_PATH.read_text(encoding="utf-8")
        match = re.search(
            r"\.model-selector-dropdown:focus-visible\s*\{([^}]*)\}",
            css,
            re.DOTALL,
        )
        self.assertIsNotNone(match, "Missing .model-selector-dropdown:focus-visible rule")
        block = match.group(1)
        self.assertIn("outline:", block)
        self.assertIn("box-shadow:", block)


if __name__ == "__main__":
    unittest.main()
