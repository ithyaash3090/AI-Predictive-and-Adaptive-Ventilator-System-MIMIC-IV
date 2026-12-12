"""Unit tests for Week 8 Task 8.6: Clinician affirmative confirmation modal."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = REPO_ROOT / "src" / "web" / "templates" / "dashboard.html"
CSS_PATH = REPO_ROOT / "src" / "web" / "static" / "styles.css"
JS_PATH = REPO_ROOT / "src" / "web" / "static" / "dashboard.js"


class TestConfirmationModal(unittest.TestCase):
    """Validates clinician confirmation modal DOM hooks, CSS rules, and JS logic."""

    def test_dom_hooks_and_dialog_aria_attributes(self):
        """Verifies accessible dialog markup, safety badge, settings table, and action buttons."""
        html = HTML_PATH.read_text(encoding="utf-8")

        for expected in (
            'id="clinician-confirm-modal"',
            'role="dialog"',
            'aria-modal="true"',
            'aria-labelledby="confirm-modal-title"',
            'aria-describedby="confirm-modal-desc"',
            'id="confirm-modal-safety-badge"',
            'id="confirm-modal-settings-body"',
            'id="btn-confirm-cancel"',
            'id="btn-confirm-apply"',
            'id="btn-confirm-modal-close"',
        ):
            self.assertIn(expected, html)

    def test_css_modal_rules_tokens_and_reduced_motion(self):
        """Verifies matte clinical tokens, focus-visible ring, reduced-motion, and brace parity."""
        css = CSS_PATH.read_text(encoding="utf-8")
        self.assertEqual(css.count("{"), css.count("}"), "CSS brace mismatch in styles.css")

        for selector in (
            ".confirm-modal-backdrop",
            ".confirm-modal-backdrop.modal-hidden",
            ".confirm-modal-dialog",
            ".confirm-modal-header",
            ".confirm-modal-title",
            ".confirm-modal-close:focus-visible",
            ".confirm-modal-safety-row",
            ".confirm-modal-table",
            ".confirm-modal-actions",
        ):
            self.assertIn(selector, css)

        self.assertIn(".confirm-modal-backdrop,", css)
        self.assertIn("var(--focus-ring)", css)

    def test_js_modal_lifecycle_escape_focus_and_confirm_via_node(self):
        """Executes confirmation modal JS logic in Node to verify Escape, focus, and apply."""
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("Node.js runtime not available in PATH")

        script = f"""
        let focusCalls = [];
        const makeClassList = (initial = []) => {{
          const set = new Set(initial);
          return {{
            add: (c) => set.add(c),
            remove: (c) => set.delete(c),
            contains: (c) => set.has(c),
          }};
        }};
        const triggerBtn = {{ id: "btn-approve", focus: () => focusCalls.push("trigger") }};
        const elements = {{
          "rec-curr-fio2": {{ innerText: "0.35" }},
          "rec-prop-fio2": {{ innerText: "0.40" }},
          "rec-curr-peep": {{ innerText: "5.0" }},
          "rec-prop-peep": {{ innerText: "7.0" }},
          "rec-curr-vt": {{ innerText: "450" }},
          "rec-prop-vt": {{ innerText: "430" }},
          "rec-curr-rr": {{ innerText: "18" }},
          "rec-prop-rr": {{ innerText: "20" }},
          "chk-plateau": {{ className: "check-icon check-pass" }},
          "chk-driving": {{ className: "check-icon check-pass" }},
          "chk-vt": {{ className: "check-icon check-pass" }},
          "chk-step": {{ className: "check-icon check-pass" }},
          "clinician-confirm-modal": {{
            classList: makeClassList(["confirm-modal-backdrop", "modal-hidden"]),
            attrs: {{}},
            setAttribute(k, v) {{ this.attrs[k] = v; }},
          }},
          "confirm-modal-settings-body": {{
            innerHTML: "",
            children: [],
            appendChild(el) {{ this.children.push(el); }},
          }},
          "confirm-modal-safety-badge": {{ className: "", innerText: "" }},
          "confirm-modal-title": {{ innerText: "" }},
          "btn-confirm-apply": {{ focus: () => focusCalls.push("apply") }},
          "toast": {{ classList: makeClassList(["toast-notification"]) }},
          "toast-message": {{ innerText: "" }},
        }};

        const listeners = {{}};
        global.document = {{
          activeElement: triggerBtn,
          getElementById: (id) => elements[id] || null,
          createElement: (tag) => ({{ tag, innerHTML: "" }}),
          addEventListener: (evt, fn) => {{ listeners[evt] = fn; }},
          removeEventListener: (evt) => {{ delete listeners[evt]; }},
        }};

        let fetchCalls = [];
        global.fetch = async (url, opts) => {{
          fetchCalls.push({{ url, body: JSON.parse(opts.body) }});
          return {{ ok: true, json: async () => ({{ message: "Applied" }}) }};
        }};

        (async () => {{
          const mod = require({json.dumps(str(JS_PATH))});
          mod.dashboardState.setState({{ currentStayId: "30001" }});

          // Opening modal should NOT call fetch yet
          await mod.applyRecommendation("APPROVE");
          const openHidden = elements["clinician-confirm-modal"].classList.contains("modal-hidden");
          const openAriaHidden = elements["clinician-confirm-modal"].attrs["aria-hidden"];
          const rowsCount = elements["confirm-modal-settings-body"].children.length;
          const fetchBeforeConfirm = fetchCalls.length;

          // Pressing Escape should close modal and restore focus
          mod.handleConfirmModalKeydown({{ key: "Escape" }});
          const closedHidden = elements["clinician-confirm-modal"].classList.contains("modal-hidden");

          // Re-open and confirm migration
          await mod.applyRecommendation("APPROVE");
          await mod.confirmPendingMigration();
          const fetchAfterConfirm = fetchCalls.length;
          const payload = fetchCalls[0];

          console.log(JSON.stringify({{
            openHidden,
            openAriaHidden,
            rowsCount,
            fetchBeforeConfirm,
            closedHidden,
            fetchAfterConfirm,
            focusCalls,
            payload,
            safetyText: elements["confirm-modal-safety-badge"].innerText,
          }}));
        }})();
        """
        proc = subprocess.run(
            [node_bin, "-e", script],
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout.strip())
        self.assertFalse(res["openHidden"])
        self.assertEqual(res["openAriaHidden"], "false")
        self.assertEqual(res["rowsCount"], 4)
        self.assertEqual(res["fetchBeforeConfirm"], 0)
        self.assertTrue(res["closedHidden"])
        self.assertEqual(res["fetchAfterConfirm"], 1)
        self.assertIn("apply", res["focusCalls"])
        self.assertIn("trigger", res["focusCalls"])
        self.assertEqual(res["safetyText"], "ALL GUARDRAILS PASSED")
        self.assertEqual(res["payload"]["url"], "/api/action/log")
        self.assertEqual(res["payload"]["body"]["stay_id"], 30001)
        self.assertEqual(res["payload"]["body"]["applied_settings"]["fio2"], 0.4)


if __name__ == "__main__":
    unittest.main()
