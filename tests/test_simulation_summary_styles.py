"""
Unit tests for Week 9 Task 9.10 (Issue #230): Comparative simulation outcome
summary pill styling in src/web/static/styles.css.

Assigned to @thiyaasrimatheswaran2087-pixel.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STYLES_PATH = PROJECT_ROOT / "src" / "web" / "static" / "styles.css"


class TestSimulationSummaryStyles(unittest.TestCase):
    """Validates simulation outcome summary pill CSS selectors, tokens, and brace parity."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.css = STYLES_PATH.read_text(encoding="utf-8")
        marker = "Simulation Outcome Summary Comparison Pills"
        idx = cls.css.find(marker)
        cls.section_css = cls.css[idx:] if idx != -1 else ""

    def test_summary_pill_selectors_and_outcome_variants(self) -> None:
        """Verify all simulation summary grid, card, and outcome pill selectors exist."""
        self.assertTrue(self.section_css, "Simulation Outcome Summary CSS section missing")
        for selector in (
            ".sim-summary-grid",
            ".sim-outcome-card",
            ".sim-outcome-card.sim-arm-fixed",
            ".sim-outcome-card.sim-arm-adaptive",
            ".sim-pills-grid",
            ".sim-summary-pill",
            ".sim-summary-pill:hover",
            ".sim-summary-pill:focus-visible",
            ".sim-summary-pill-label",
            ".sim-summary-pill-value",
            ".sim-pill-hypoxemic",
            ".sim-pill-driving-pressure",
            ".sim-pill-mean-spo2",
            ".sim-pill-safety-compliance",
            ".sim-summary-pill.is-protected",
            ".sim-summary-pill.is-improved",
            ".sim-summary-pill.is-elevated",
        ):
            self.assertIn(selector, self.section_css, f"Missing CSS selector: {selector}")

    def test_matte_clinical_tokens_wcag_aa_and_no_neon_glow(self) -> None:
        """Verify matte clinical tokens, focus ring, and absence of neon glow shadows."""
        for token in (
            "var(--bg-primary)",
            "var(--bg-card)",
            "var(--bg-card-hover)",
            "var(--border-subtle)",
            "var(--text-primary)",
            "var(--text-secondary)",
            "var(--font-mono)",
            "var(--status-normal)",
            "var(--status-critical)",
            "var(--badge-normal-bg)",
            "var(--badge-normal-border)",
            "var(--badge-normal-text)",
            "var(--badge-warning-bg)",
            "var(--badge-warning-border)",
            "var(--badge-warning-text)",
            "var(--badge-critical-bg)",
            "var(--badge-critical-border)",
            "var(--badge-critical-text)",
            "var(--accent-cyan)",
            "var(--focus-ring)",
        ):
            self.assertIn(token, self.section_css, f"Missing matte clinical token: {token}")

        self.assertIn("box-shadow: none;", self.section_css)
        self.assertNotIn("-glow", self.section_css)

        focus_match = re.search(
            r"\.sim-summary-pill:focus-visible\s*\{([^}]*)\}",
            self.section_css,
            re.DOTALL,
        )
        self.assertIsNotNone(focus_match)
        self.assertIn("outline:", focus_match.group(1))
        self.assertIn("var(--focus-ring)", focus_match.group(1))

    def test_responsive_grid_reduced_motion_and_brace_parity(self) -> None:
        """Verify responsive grid rules, reduced-motion handling, and balanced braces."""
        self.assertIn("display: grid;", self.section_css)
        self.assertIn("grid-template-columns: repeat(2, minmax(0, 1fr));", self.section_css)
        self.assertIn("grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));", self.section_css)
        self.assertIn("@media (max-width: 768px)", self.section_css)
        self.assertIn("@media (prefers-reduced-motion: reduce)", self.section_css)

        open_braces = self.css.count("{")
        close_braces = self.css.count("}")
        self.assertEqual(
            open_braces,
            close_braces,
            f"CSS brace mismatch in styles.css: {open_braces} vs {close_braces}",
        )


if __name__ == "__main__":
    unittest.main()
