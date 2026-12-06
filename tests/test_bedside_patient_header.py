"""
Unit tests for the bedside patient profile header in dashboard.html.
Verifies Task 5.2 requirements: preserved DOM IDs, semantic ARIA landmarks,
Predicted Body Weight (PBW) display, ICU stay/admission metadata badge, and
responsive wrapping classes.
"""

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html"
STYLES_PATH = PROJECT_ROOT / "src" / "web" / "static" / "styles.css"

REQUIRED_DOM_IDS = [
    "patient-select",
    "badge-patient-id",
    "badge-age-gender",
    "badge-pbw",
    "badge-diagnoses",
    "badge-deterioration-flag",
]


class TestBedsidePatientHeader(unittest.TestCase):
    """Test suite for bedside patient profile header bar and accessibility."""

    @classmethod
    def setUpClass(cls):
        cls.html = TEMPLATE_PATH.read_text(encoding="utf-8")
        cls.css = STYLES_PATH.read_text(encoding="utf-8")

    def test_preserved_dom_ids(self):
        """Verifies all required bedside patient header DOM IDs are preserved."""
        for dom_id in REQUIRED_DOM_IDS:
            self.assertIn(f'id="{dom_id}"', self.html, f"Missing required DOM ID: {dom_id}")

    def test_semantic_landmark_and_aria_attributes(self):
        """Verifies semantic section/region landmark and ARIA labels on header and controls."""
        header_match = re.search(
            r'<section\s+class="patient-bar glass-card"[^>]*>',
            self.html,
        )
        self.assertIsNotNone(header_match, "Expected <section class='patient-bar glass-card'> landmark")
        header_tag = header_match.group(0)
        self.assertIn('role="region"', header_tag)
        self.assertIn('aria-label="', header_tag)

        self.assertIn('id="patient-demographics-chips" role="group"', self.html)
        self.assertIn('aria-label="Select active ICU patient stay"', self.html)
        self.assertIn('id="badge-deterioration-flag" role="status" aria-live="polite"', self.html)

    def test_pbw_and_admission_stay_details(self):
        """Verifies explicit PBW display and ICU admission/stay metadata badge."""
        self.assertIn('id="badge-pbw"', self.html)
        self.assertIn("Predicted Body Weight", self.html)
        self.assertIn('id="badge-admission-stay"', self.html)
        self.assertIn("ICU Stay:", self.html)

    def test_responsive_wrapping_css_rules(self):
        """Verifies .patient-bar and .patient-chips support clean flex wrapping."""
        self.assertIn(".patient-bar", self.css)
        self.assertIn(".patient-chips", self.css)
        self.assertIn("flex-wrap: wrap;", self.css)


if __name__ == "__main__":
    unittest.main(verbosity=2)
