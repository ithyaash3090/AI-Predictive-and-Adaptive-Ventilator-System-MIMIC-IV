"""Unit tests for Week 7 Task 7.2: Early warning lead-time badge and countdown clock."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = REPO_ROOT / "src" / "web" / "templates" / "dashboard.html"
CSS_PATH = REPO_ROOT / "src" / "web" / "static" / "styles.css"
JS_PATH = REPO_ROOT / "src" / "web" / "static" / "dashboard.js"


class TestLeadTimeBadgeComponent(unittest.TestCase):
    """Validates lead-time badge DOM hooks, CSS tokens, and JS formatting/boundary logic."""

    def test_dom_hooks_and_accessible_attributes(self):
        """Verifies lead-time banner DOM IDs and ARIA live region attributes."""
        html = HTML_PATH.read_text(encoding="utf-8")

        for expected in (
            'id="lead-time-banner"',
            'role="status"',
            'aria-live="polite"',
            'id="lead-time-urgency-badge"',
            'id="lead-time-countdown"',
            'id="lead-time-subtext"',
            "lead-time-banner",
        ):
            self.assertIn(expected, html)

    def test_css_lead_time_tokens_and_brace_parity(self):
        """Verifies matte clinical styles, urgency modifiers, and CSS brace parity."""
        css = CSS_PATH.read_text(encoding="utf-8")
        self.assertEqual(css.count("{"), css.count("}"), "CSS brace mismatch in styles.css")

        for selector in (
            ".lead-time-banner",
            ".lead-time-meta",
            ".lead-time-badge",
            ".lead-time-countdown",
            ".lead-time-subtext",
            ".lead-time-banner.lead-time-normal",
            ".lead-time-banner.lead-time-guarded",
            ".lead-time-banner.lead-time-warning",
            ".lead-time-banner.lead-time-critical",
        ):
            self.assertIn(selector, css)

    def test_js_exports_and_trajectory_wiring(self):
        """Verifies helper definitions, renderLongitudinalTelemetry wiring, and exports."""
        js = JS_PATH.read_text(encoding="utf-8")

        for symbol in (
            "function getLeadTimeUrgencyState",
            "function formatLeadTimeCountdown",
            "function computeEstimatedLeadTimeMinutes",
            "function updateLeadTimeBadge",
            "updateLeadTimeBadge(risk, ts, currentIdx);",
        ):
            self.assertIn(symbol, js)

    def test_js_formatting_and_boundary_inputs_via_node(self):
        """Executes dashboard.js helpers in Node (if installed) to verify boundary behavior."""
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("Node.js runtime not available in PATH")

        script = f"""
        global.document = {{
          getElementById: () => null,
          addEventListener: () => {{}},
        }};
        const mod = require({json.dumps(str(JS_PATH))});
        const out = {{
          fmtNeg: mod.formatLeadTimeCountdown(-10),
          fmtZero: mod.formatLeadTimeCountdown(0),
          fmtNaN: mod.formatLeadTimeCountdown(NaN),
          fmt45: mod.formatLeadTimeCountdown(45),
          fmt230: mod.formatLeadTimeCountdown(230),
          urgLow: mod.getLeadTimeUrgencyState(0.1).key,
          urgGuarded: mod.getLeadTimeUrgencyState(0.35).key,
          urgHigh: mod.getLeadTimeUrgencyState(0.6).key,
          urgCrit: mod.getLeadTimeUrgencyState(0.9).key,
          minCrit: mod.computeEstimatedLeadTimeMinutes(1.5),
          minNaN: mod.computeEstimatedLeadTimeMinutes(NaN),
          minTraj: mod.computeEstimatedLeadTimeMinutes(0.2, [
            {{ predicted_risk_xgb: 0.2 }},
            {{ predicted_risk_xgb: 0.65 }}
          ], 0),
        }};
        console.log(JSON.stringify(out));
        """
        proc = subprocess.run(
            [node_bin, "-e", script],
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout.strip())
        self.assertEqual(res["fmtNeg"], "0m")
        self.assertEqual(res["fmtZero"], "0m")
        self.assertEqual(res["fmtNaN"], "0m")
        self.assertEqual(res["fmt45"], "45m")
        self.assertEqual(res["fmt230"], "3h 50m")
        self.assertEqual(res["urgLow"], "NORMAL")
        self.assertEqual(res["urgGuarded"], "GUARDED")
        self.assertEqual(res["urgHigh"], "HIGH RISK")
        self.assertEqual(res["urgCrit"], "CRITICAL")
        self.assertEqual(res["minCrit"], 15)
        self.assertGreaterEqual(res["minNaN"], 230)
        self.assertEqual(res["minTraj"], 60)


if __name__ == "__main__":
    unittest.main()
