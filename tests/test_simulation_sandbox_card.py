"""
Unit tests for Week 9 Task 9.2 (Issue #222): Lung Simulator Sandbox control card
in src/web/templates/dashboard.html and matte clinical styling in
src/web/static/styles.css.

Assigned to @thiyaasrimatheswaran2087-pixel.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html"
CSS_PATH = PROJECT_ROOT / "src" / "web" / "static" / "styles.css"


class TestSimulationSandboxCard(unittest.TestCase):
    """Validates Lung Simulator Sandbox control card DOM, ARIA, and CSS rules."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.html = HTML_PATH.read_text(encoding="utf-8")
        cls.css = CSS_PATH.read_text(encoding="utf-8")

    def test_sandbox_controls_dom_ids_and_accessibility_attributes(self) -> None:
        """Verify semantic landmarks, profile selector, Play/Pause/Reset, and preserved JS IDs."""
        self.assertIn(
            'id="sim-sandbox-control-card" class="glass-card sim-sandbox-card" '
            'role="region" aria-label="Lung Simulator Sandbox Control Card"',
            self.html,
        )
        self.assertIn(
            'id="sim-sandbox-status" class="badge badge-supervised sim-sandbox-status" '
            'role="status" aria-live="polite"',
            self.html,
        )

        # Patient profile selector options and label association
        self.assertIn('<label for="sim-profile-select"', self.html)
        self.assertIn('id="sim-profile-select"', self.html)
        self.assertIn('aria-label="Select patient physiological lung profile"', self.html)
        for profile_val in ("normal", "ards", "copd", "severe_hypoxemia"):
            self.assertIn(f'value="{profile_val}"', self.html)

        # Preserved dashboard.js IDs and labels
        for preserved_id in (
            "slider-severity",
            "sim-severity-val",
            "slider-duration",
            "sim-hours-val",
            "sim-spo2-chart",
            "sim-dp-chart",
            "sim-fixed-min-spo2",
            "sim-fixed-max-dp",
            "sim-fixed-strain-hrs",
            "sim-adapt-min-spo2",
            "sim-adapt-max-dp",
            "sim-adapt-hypox-hrs",
        ):
            self.assertIn(f'id="{preserved_id}"', self.html, f"Missing preserved DOM ID: {preserved_id}")

        self.assertIn('<label for="slider-severity"', self.html)
        self.assertIn('<label for="slider-duration"', self.html)

        # Semantic Play, Pause, Reset buttons inside playback group
        self.assertIn('id="sim-playback-controls" class="sim-playback-controls" role="group"', self.html)
        for btn_id, aria_label in (
            ("btn-sim-play", "Play simulation trajectory"),
            ("btn-sim-pause", "Pause simulation playback"),
            ("btn-sim-reset", "Reset simulation parameters and charts"),
        ):
            pattern = rf'<button[^>]*type="button"[^>]*id="{btn_id}"[^>]*aria-label="{aria_label}"'
            self.assertRegex(self.html, pattern)

        self.assertIn('id="btn-sim-play"', self.html)
        self.assertIn('onclick="runLiveSimulation()"', self.html)
        self.assertRegex(self.html, r'id="btn-sim-play"[^>]*aria-pressed="false"')
        self.assertRegex(self.html, r'id="btn-sim-pause"[^>]*aria-pressed="false"')

    def test_matte_clinical_css_tokens_focus_visible_and_brace_parity(self) -> None:
        """Verify matte clinical tokens, keyboard :focus-visible rings, and valid CSS structure."""
        self.assertEqual(self.css.count("{"), self.css.count("}"), "CSS brace mismatch in styles.css")

        for selector in (
            ".sim-sandbox-card",
            ".sim-sandbox-header",
            ".sim-sandbox-title",
            ".sim-controls-bar",
            ".sim-profile-group",
            ".sim-profile-select",
            ".sim-profile-select:focus-visible",
            ".sim-playback-controls",
            ".sim-control-btn",
            ".sim-control-btn:focus-visible",
            ".sim-btn-play[aria-pressed=\"true\"]",
            ".sim-btn-pause",
            ".sim-btn-reset",
        ):
            self.assertIn(selector, self.css)

        focus_btn_match = re.search(
            r"\.sim-control-btn:focus-visible\s*\{([^}]*)\}",
            self.css,
            re.DOTALL,
        )
        self.assertIsNotNone(focus_btn_match)
        self.assertIn("outline:", focus_btn_match.group(1))
        self.assertIn("var(--focus-ring)", focus_btn_match.group(1))

        focus_select_match = re.search(
            r"\.sim-profile-select:focus-visible\s*\{([^}]*)\}",
            self.css,
            re.DOTALL,
        )
        self.assertIsNotNone(focus_select_match)
        self.assertIn("var(--focus-ring)", focus_select_match.group(1))

        for token in (
            "var(--bg-card)",
            "var(--bg-primary)",
            "var(--border-subtle)",
            "var(--accent-cyan)",
            "var(--status-normal)",
            "var(--badge-warning-bg)",
        ):
            self.assertIn(token, self.css)

        self.assertIn("@media (max-width: 768px)", self.css)


if __name__ == "__main__":
    unittest.main()
