"""Unit tests for Week 8 Task 8.2: 7-point clinical safety verification checklist card."""

import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = REPO_ROOT / "src" / "web" / "templates" / "dashboard.html"
CSS_PATH = REPO_ROOT / "src" / "web" / "static" / "styles.css"


class TestSafetyChecklistCard(unittest.TestCase):
    """Validates 7-point clinical safety checklist HTML, ARIA roles, and CSS tokens."""

    def test_all_seven_checklist_items_and_aria_markup(self):
        """Verifies all 7 interactive checklist items, bounds, and semantic ARIA roles."""
        html = HTML_PATH.read_text(encoding="utf-8")

        self.assertEqual(html.count('id="safety-checklist-card"'), 1)
        self.assertIn('role="region" aria-label="7-Point Clinical Safety Verification Checklist"', html)
        self.assertIn('class="safety-verification-list" role="list"', html)
        self.assertEqual(html.count('class="safety-verification-item" role="listitem"'), 7)

        expected_ids = (
            "safety-chk-pbw-vt",
            "safety-chk-pplat",
            "safety-chk-deltap",
            "safety-chk-peep-step",
            "safety-chk-fio2-step",
            "safety-chk-abg",
            "safety-chk-clinician",
        )
        for chk_id in expected_ids:
            self.assertIn(f'id="{chk_id}"', html)
            self.assertIn(f'for="{chk_id}"', html)

        for phrase in (
            "4.0 - 8.0 mL/kg PBW",
            "Pplat &le; 30 cmH2O",
            "DeltaP &le; 14 cmH2O",
            "PEEP Step",
            "FiO2 Step",
            "PaCO2",
            "Clinician Confirmation Sign-Off",
        ):
            self.assertIn(phrase, html)

    def test_css_safety_checklist_tokens_and_brace_parity(self):
        """Verifies matte clinical tokens, focus-visible ring, and CSS brace parity."""
        css = CSS_PATH.read_text(encoding="utf-8")
        self.assertEqual(css.count("{"), css.count("}"), "CSS brace mismatch in styles.css")

        for selector in (
            ".safety-checklist-card",
            ".safety-verification-list",
            ".safety-verification-item",
            ".safety-verification-item:hover",
            ".safety-check-input",
            ".safety-check-input:focus-visible",
            ".safety-check-label",
            ".safety-check-title",
            ".safety-check-detail",
        ):
            self.assertIn(selector, css)

        for token in (
            "var(--bg-primary)",
            "var(--bg-card-hover)",
            "var(--border-subtle)",
            "var(--border-hover)",
            "var(--text-primary)",
            "var(--text-secondary)",
            "var(--focus-ring)",
        ):
            self.assertIn(token, css)


if __name__ == "__main__":
    unittest.main()
