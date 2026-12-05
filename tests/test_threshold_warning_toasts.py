"""
Unit tests for the telemetry threshold warning toast notification component
in src/web/static/styles.css, src/web/static/dashboard.js, and dashboard.html.
Verifies Task 3.6 requirements: severity CSS classes, reduced-motion safeguards,
threshold evaluation rules, ARIA alert handling, and anti-spam cooldown logic.
"""

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STYLES_PATH = PROJECT_ROOT / "src" / "web" / "static" / "styles.css"
DASHBOARD_JS_PATH = PROJECT_ROOT / "src" / "web" / "static" / "dashboard.js"
TEMPLATE_PATH = PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html"


class TestThresholdWarningToasts(unittest.TestCase):
    """Test suite for telemetry threshold warning toast notifications."""

    @classmethod
    def setUpClass(cls):
        cls.css = STYLES_PATH.read_text(encoding="utf-8")
        cls.js = DASHBOARD_JS_PATH.read_text(encoding="utf-8")
        cls.html = TEMPLATE_PATH.read_text(encoding="utf-8")

    def test_toast_severity_css_classes_and_tokens(self):
        """Verifies severity modifier classes use WCAG AA dark-mode urgency tokens."""
        expected_pairs = [
            (".toast-normal", "--status-normal"),
            (".toast-warning", "--status-warning"),
            (".toast-critical", "--status-critical"),
            (".toast-supervised", "--status-supervised"),
        ]
        for cls_name, token_name in expected_pairs:
            self.assertIn(cls_name, self.css, f"Missing CSS class: {cls_name}")
            self.assertIn(token_name, self.css, f"Missing urgency token: {token_name}")

    def test_toast_reduced_motion_safeguards(self):
        """Verifies reduced-motion media query covers toast-notification and toast-critical."""
        match = re.search(
            r"@media\s*\(\s*prefers-reduced-motion\s*:\s*reduce\s*\)\s*\{([\s\S]*)\}",
            self.css,
        )
        self.assertIsNotNone(match, "Missing @media (prefers-reduced-motion: reduce) block")
        block = match.group(1)
        self.assertIn(".toast-notification", block)
        self.assertIn(".toast-critical", block)

    def test_show_toast_signature_and_aria_alerts(self):
        """Verifies showToast supports severity/durationMs with backwards compatibility and ARIA."""
        self.assertRegex(
            self.js,
            r'function\s+showToast\s*\(\s*message\s*,\s*severity\s*=\s*"normal"\s*,\s*durationMs\s*=\s*3500\s*\)',
        )
        self.assertIn('toast.setAttribute("role", "alert")', self.js)
        self.assertIn('toast.setAttribute("aria-live", "assertive")', self.js)
        self.assertIn('toast.setAttribute("role", "status")', self.js)
        self.assertIn('toast.setAttribute("aria-live", "polite")', self.js)

    def test_threshold_evaluation_rules_and_cooldown(self):
        """Verifies evaluateThresholdToast checks clinical thresholds and enforces cooldown."""
        self.assertIn("function evaluateThresholdToast(", self.js)
        self.assertIn("TOAST_COOLDOWN_MS", self.js)
        self.assertIn("toastCooldownMap", self.js)
        self.assertIn("spo2 < 90.0", self.js)
        self.assertIn("plateau > 30.0", self.js)
        self.assertIn("rox < 4.88", self.js)
        self.assertIn("dp > 14.0", self.js)
        self.assertIn("evaluateThresholdToast(", self.js)

    def test_dashboard_html_toast_markup_intact(self):
        """Verifies existing #toast and #toast-message markup remains intact in dashboard.html."""
        self.assertIn('id="toast"', self.html)
        self.assertIn('class="toast-notification"', self.html)
        self.assertIn('id="toast-message"', self.html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
