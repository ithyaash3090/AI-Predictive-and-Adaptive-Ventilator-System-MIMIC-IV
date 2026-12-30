"""
Unit tests for accessible dashboard color palettes and WCAG AA compliance.
Verifies Task 2.2 requirements in src/web/static/styles.css.
"""

from __future__ import annotations

import re
import shutil
import subprocess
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
        """Check the colors actually shipped for both dashboard themes."""
        css = STYLES_PATH.read_text(encoding="utf-8")
        for selector in (":root", ':root[data-theme="light"]'):
            block = css.split(selector + " {", 1)[1].split("}", 1)[0]
            colors = dict(re.findall(r"--([\w-]+):\s*(#[\da-fA-F]{6});", block))
            for surface in ("bg-primary", "bg-card"):
                for text in ("text-primary", "text-secondary", "text-muted", "accent-cyan"):
                    with self.subTest(selector=selector, surface=surface, text=text):
                        ratio = calculate_contrast_ratio(colors[surface], colors[text])
                        self.assertGreaterEqual(ratio, 7.0 if text == "text-primary" else 4.5)

    def test_dashboard_template_integration(self):
        """Verifies that dashboard template contains elements styled with dark mode tokens."""
        html = TEMPLATE_PATH.read_text(encoding="utf-8")
        self.assertIn('data-theme="dark"', html)
        actions = html.split('class="station-actions"', 1)[1].split("</div>", 1)[0]
        self.assertIn('id="btn-theme-toggle"', actions)
        self.assertIn('aria-label="Switch to light mode"', actions)
        self.assertIn('id="btn-alert-sound-toggle"', actions)
        self.assertIn("dashboard-container", html, "Missing dashboard-container in dashboard.html")
        self.assertIn("glass-card", html, "Missing glass-card in dashboard.html")

    @unittest.skipUnless(shutil.which("node"), "Requires Node.js")
    def test_theme_toggle_and_restoration(self):
        """Theme changes redraw charts in place and still work when storage is blocked."""
        script = r"""
        const assert = require("node:assert/strict");
        const fs = require("node:fs");
        const vm = require("node:vm");
        const html = fs.readFileSync("src/web/templates/dashboard.html", "utf8");
        const restore = html.match(/<script>([\s\S]*?)<\/script>/)[1];
        const dashboard = fs.readFileSync("src/web/static/dashboard.js", "utf8");
        const root = { dataset: { theme: "dark" }, classList: { add() {}, remove() {} } };
        const button = {
          querySelector() { return this; },
          setAttribute(key, value) { this[key] = value; },
          addEventListener(event, handle) { this[event] = handle; },
        };
        const saved = new Map();
        const context = vm.createContext({
          document: { documentElement: root, getElementById: () => button, addEventListener() {} },
          localStorage: { getItem: key => saved.get(key), setItem: (key, value) => saved.set(key, value) },
        });
        vm.runInContext(restore, context);
        vm.runInContext(dashboard, context);
        const store = vm.runInContext("dashboardState", context);
        const updates = [];
        const chart = { update(mode) { updates.push(mode); } };
        store.setState({ charts: { timeseriesChart: chart }, alertSoundEnabled: true });
        context.initThemeToggle();
        assert.equal(button["aria-label"], "Switch to light mode");
        button.click();
        assert.equal(root.dataset.theme, "light");
        assert.equal(button["aria-label"], "Switch to dark mode");
        assert.equal(store.getState().alertSoundEnabled, true);
        assert.equal(store.getState().charts.timeseriesChart, chart);
        assert.deepEqual(updates, ["none"]);

        root.dataset.theme = "dark";
        vm.runInContext(restore, context);
        assert.equal(root.dataset.theme, "light");
        context.localStorage = undefined;
        button.click();
        assert.equal(root.dataset.theme, "dark");
        vm.runInContext(restore, context);
        assert.equal(root.dataset.theme, "dark");
        """
        subprocess.run(["node", "-e", script], cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
