"""
Unit tests for the centralized client-side TelemetryStore / dashboardState container
in src/web/static/dashboard.js.
Verifies Task 3.2 requirements: state container structure, lifecycle methods,
subscriber hooks, preserved DOM callbacks, and stale async response protection.
"""

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_JS_PATH = PROJECT_ROOT / "src" / "web" / "static" / "dashboard.js"


class TestTelemetryStateContainer(unittest.TestCase):
    """Test suite for TelemetryStore and dashboardState in dashboard.js."""

    @classmethod
    def setUpClass(cls):
        cls.js = DASHBOARD_JS_PATH.read_text(encoding="utf-8")

    def test_loose_top_level_globals_removed(self):
        """Verifies loose mutable top-level globals have been replaced by the state store."""
        loose_globals = [
            "let currentStayId",
            "let currentPatientData",
            "let timeseriesChart",
            "let rocChart",
            "let simSpo2Chart",
            "let simDpChart",
            "let autonomousMode",
        ]
        for decl in loose_globals:
            self.assertNotIn(decl, self.js, f"Loose top-level mutable global still present: {decl}")

    def test_telemetry_store_structure_and_initial_state(self):
        """Verifies TelemetryStore, dashboardState, and initial state keys are defined."""
        self.assertIn("TelemetryStore", self.js)
        self.assertIn("const dashboardState = createTelemetryStore(", self.js)
        required_keys = [
            "currentStayId:",
            "currentPatientData:",
            "activeTab:",
            "autonomousMode:",
            "charts:",
            "timeseriesChart:",
            "rocChart:",
            "simSpo2Chart:",
            "simDpChart:",
        ]
        for key in required_keys:
            self.assertIn(key, self.js, f"Missing state key in dashboardState: {key}")

    def test_lifecycle_methods_and_immutable_snapshots(self):
        """Verifies getState, setState, subscribe, resetPatientState, and Object.freeze snapshots."""
        for method in ["getState", "setState", "subscribe", "resetPatientState"]:
            self.assertRegex(
                self.js,
                rf"function\s+{method}\s*\(",
                f"Missing lifecycle method: {method}",
            )
        self.assertIn("Object.freeze(", self.js, "getState() should return immutable snapshot")
        self.assertIn("listeners.forEach(", self.js, "setState() must notify subscribers")
        self.assertIn("listeners.add(listener)", self.js, "subscribe() must register listener")
        self.assertIn("listeners.delete(listener)", self.js, "subscribe() must return unsubscribe fn")

    def test_preserved_dom_callbacks(self):
        """Verifies backwards-compatible DOM callbacks remain intact for dashboard.html."""
        callbacks = [
            "onPatientChange",
            "switchTab",
            "showToast",
            "toggleAutonomousMode",
            "applyRecommendation",
            "openModifyModal",
            "runLiveSimulation",
            "updateSimSeverity",
        ]
        for fn_name in callbacks:
            self.assertRegex(
                self.js,
                rf"(?:async\s+)?function\s+{fn_name}\s*\(",
                f"Missing preserved DOM callback: {fn_name}",
            )

    def test_stale_async_response_guard(self):
        """Verifies onPatientChange guards against stale /api/patient/{stayId} responses."""
        match = re.search(
            r"async\s+function\s+onPatientChange\s*\(stayId\)\s*\{([\s\S]*?)^\}",
            self.js,
            re.MULTILINE,
        )
        self.assertIsNotNone(match, "onPatientChange function not found")
        body = match.group(1)
        self.assertIn("requestedStayId", body)
        self.assertIn("dashboardState.getState().currentStayId", body)
        self.assertIn("!== requestedStayId", body)
        self.assertIn("dashboardState.resetPatientState()", body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
