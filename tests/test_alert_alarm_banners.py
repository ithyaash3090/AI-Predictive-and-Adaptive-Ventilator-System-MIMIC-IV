"""
Unit tests for the opt-in Web Audio API alert sound toggle and dynamic visual
alarm banners in dashboard.js, dashboard.html, and styles.css.
Verifies Task 6.6 requirements: DOM hooks, default muted state, Web Audio API
synthesis gating, visual alarm banner evaluation/dismissal, and CSS styles.
"""

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html"
STYLES_PATH = PROJECT_ROOT / "src" / "web" / "static" / "styles.css"
DASHBOARD_JS_PATH = PROJECT_ROOT / "src" / "web" / "static" / "dashboard.js"


class TestAlertAlarmBanners(unittest.TestCase):
    """Test suite for dynamic alert sound toggle and visual alarm banners."""

    @classmethod
    def setUpClass(cls):
        cls.html = TEMPLATE_PATH.read_text(encoding="utf-8")
        cls.css = STYLES_PATH.read_text(encoding="utf-8")
        cls.js = DASHBOARD_JS_PATH.read_text(encoding="utf-8")

    def test_dom_hooks_and_default_muted_markup(self):
        """Verifies accessible mute/unmute toggle and visual alarm banner DOM hooks."""
        self.assertIn('id="btn-alert-sound-toggle"', self.html)
        self.assertIn('aria-pressed="false"', self.html)
        self.assertIn("Audio: MUTED", self.html)
        self.assertIn('onclick="toggleAlertSound()"', self.html)

        self.assertIn('id="clinical-alarm-banner"', self.html)
        self.assertIn('id="alarm-banner-severity"', self.html)
        self.assertIn('id="alarm-banner-message"', self.html)
        self.assertIn('id="btn-dismiss-alarm"', self.html)
        self.assertIn('onclick="dismissAlarmBanner()"', self.html)

    def test_default_muted_state_and_webaudio_synthesis_in_js(self):
        """Verifies alertSoundEnabled defaults to false and Web Audio API is gated."""
        self.assertIn("alertSoundEnabled: false", self.js)
        self.assertRegex(self.js, r"function\s+toggleAlertSound\s*\(")
        self.assertRegex(self.js, r"function\s+playAlertTone\s*\(")
        self.assertIn("if (!dashboardState.getState().alertSoundEnabled)", self.js)
        self.assertIn("window.AudioContext || window.webkitAudioContext", self.js)
        self.assertIn("createOscillator", self.js)
        self.assertIn("createGain", self.js)

    def test_visual_alarm_banner_evaluation_and_dismissal(self):
        """Verifies alarm banner evaluation, rendering, and dismissal functions."""
        for fn_name in [
            "evaluateVisualAlarmBanner",
            "renderAlarmBanner",
            "dismissAlarmBanner",
        ]:
            self.assertRegex(self.js, rf"function\s+{fn_name}\s*\(")

        self.assertIn("alarmBannerDismissed: true", self.js)
        self.assertIn("evaluateVisualAlarmBanner(", self.js)

    def test_alarm_banner_and_toggle_styles(self):
        """Verifies CSS rules for alert sound toggle, alarm banners, and reduced motion."""
        for cls_name in [
            ".alert-sound-btn",
            ".alarm-banner",
            ".alarm-banner-warning",
            ".alarm-banner-critical",
            ".alarm-dismiss-btn",
        ]:
            self.assertIn(cls_name, self.css, f"Missing CSS rule: {cls_name}")
        self.assertEqual(self.css.count("{"), self.css.count("}"), "Unbalanced CSS braces")


if __name__ == "__main__":
    unittest.main(verbosity=2)
