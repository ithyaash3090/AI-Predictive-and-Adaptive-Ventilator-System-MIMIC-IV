"""
Unit tests for modular patient telemetry card layout, semantic HTML,
preserved DOM IDs, ARIA accessibility attributes, and responsive CSS tokens.
Verifies Task 2.6 requirements in src/web/templates/dashboard.html and src/web/static/styles.css.
"""

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html"
STYLES_PATH = PROJECT_ROOT / "src" / "web" / "static" / "styles.css"

TELEMETRY_METRICS = ["spo2", "fio2", "peep", "dp", "vt", "rr", "rox", "map"]


class TestModularTelemetryCards(unittest.TestCase):
    """Test suite for modular patient telemetry cards and accessibility."""

    @classmethod
    def setUpClass(cls):
        cls.html = TEMPLATE_PATH.read_text(encoding="utf-8")
        cls.css = STYLES_PATH.read_text(encoding="utf-8")

    def test_semantic_article_cards_present(self):
        """Verifies all 8 telemetry cards use semantic <article class='telemetry-tile ...'>."""
        articles = re.findall(r'<article\s+class="telemetry-tile[^"]*"[^>]*>', self.html)
        self.assertEqual(
            len(articles),
            len(TELEMETRY_METRICS),
            f"Expected {len(TELEMETRY_METRICS)} <article class='telemetry-tile'> cards, found {len(articles)}",
        )

    def test_preserved_dom_ids(self):
        """Verifies all DOM IDs expected by dashboard.js are preserved."""
        for metric in TELEMETRY_METRICS:
            self.assertIn(f'id="card-{metric}"', self.html, f"Missing card-{metric}")
            self.assertIn(f'id="badge-status-{metric}"', self.html, f"Missing badge-status-{metric}")
            self.assertIn(f'id="val-{metric}"', self.html, f"Missing val-{metric}")
        self.assertIn('id="val-vt-kg"', self.html, "Missing val-vt-kg")

    def test_consistent_subregions(self):
        """Verifies each card contains header, label, status badge, value, and footer target."""
        headers = re.findall(r'<header\s+class="tile-header">', self.html)
        footers = re.findall(r'<footer\s+class="tile-footer">', self.html)
        self.assertEqual(len(headers), len(TELEMETRY_METRICS), "Each card must have <header class='tile-header'>")
        self.assertEqual(len(footers), len(TELEMETRY_METRICS), "Each card must have <footer class='tile-footer'>")

    def test_accessibility_aria_attributes(self):
        """Verifies role='region', aria-label on cards, and aria-live='polite' on values."""
        self.assertIn('class="telemetry-grid" role="region" aria-label="Patient Telemetry Metrics"', self.html)
        for metric in TELEMETRY_METRICS:
            card_pattern = rf'<article[^>]*id="card-{metric}"[^>]*>'
            match = re.search(card_pattern, self.html)
            self.assertIsNotNone(match, f"Card article for {metric} not found")
            tag = match.group(0)
            self.assertIn('role="region"', tag, f"Missing role='region' on card-{metric}")
            self.assertIn('aria-label="', tag, f"Missing aria-label on card-{metric}")

            val_pattern = rf'<div[^>]*id="val-{metric}"[^>]*>'
            val_match = re.search(val_pattern, self.html)
            self.assertIsNotNone(val_match, f"Value container for {metric} not found")
            self.assertIn('aria-live="polite"', val_match.group(0), f"Missing aria-live='polite' on val-{metric}")

    def test_styles_use_darkmode_tokens_and_responsive_grid(self):
        """Verifies styles.css uses --bg-card, --border-subtle, --status-*, and responsive grid rules."""
        self.assertIn("background: var(--bg-card);", self.css)
        self.assertIn("border: 1px solid var(--border-subtle);", self.css)
        for status in ["normal", "warning", "critical", "supervised"]:
            self.assertIn(f"var(--status-{status})", self.css)
        self.assertIn("@media (max-width: 992px)", self.css)
        self.assertIn("@media (max-width: 576px)", self.css)


if __name__ == "__main__":
    unittest.main(verbosity=2)
