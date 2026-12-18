"""Unit tests for Week 10 Task 10.2: Centralized FastAPI REST client helpers."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
JS_PATH = REPO_ROOT / "src" / "web" / "static" / "dashboard.js"


class TestFrontendRestClient(unittest.TestCase):
    """Validates centralized REST endpoint helpers, HTTP error handling, and store updates."""

    def test_rest_helper_definitions_and_exports(self):
        """Verifies REST endpoint constants and centralized fetch helpers exist in dashboard.js."""
        js = JS_PATH.read_text(encoding="utf-8")

        for symbol in (
            "DEFAULT_API_TIMEOUT_MS",
            "REST_ENDPOINTS",
            "fetchJsonWithTimeout",
            "fetchPatientsList",
            "fetchPatientTelemetry",
            "fetchAdaptiveRecommendation",
            "fetchBenchmarkMetrics",
            "postClinicianActionLog",
            "postSimulationRun",
            "/api/patients",
            "/api/adaptive/recommend",
            "/api/benchmark",
            "/api/action/log",
            "/api/simulation/run",
        ):
            self.assertIn(symbol, js)

    def test_rest_client_success_http_error_and_timeout_via_node(self):
        """Executes REST helpers in Node to verify HTTP status checks, timeouts, and store state."""
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("Node.js runtime not available in PATH")

        script = f"""
        global.document = {{
          getElementById: () => null,
          addEventListener: () => {{}},
        }};

        const calls = [];
        let mode = "ok";
        global.fetch = async (url, opts) => {{
          calls.push({{ url, method: (opts && opts.method) || "GET" }});
          if (mode === "http_500") {{
            return {{ ok: false, status: 500, json: async () => ({{}}) }};
          }}
          if (mode === "abort") {{
            const err = new Error("Aborted");
            err.name = "AbortError";
            throw err;
          }}
          return {{ ok: true, status: 200, json: async () => ({{ status: "ok", url }}) }};
        }};

        (async () => {{
          const mod = require({json.dumps(str(JS_PATH))});

          const p1 = await mod.fetchPatientsList();
          const s1 = mod.dashboardState.getState();

          const p2 = await mod.fetchPatientTelemetry("30001");
          const p3 = await mod.fetchAdaptiveRecommendation({{ fio2: 0.4 }});
          const p4 = await mod.fetchBenchmarkMetrics();
          const p5 = await mod.postClinicianActionLog({{ stay_id: 30001 }});
          const p6 = await mod.postSimulationRun({{ total_steps: 24 }});

          let httpErr = null;
          mode = "http_500";
          try {{
            await mod.fetchBenchmarkMetrics();
          }} catch (e) {{
            httpErr = e.message;
          }}
          const sErr = mod.dashboardState.getState();

          let abortErr = null;
          mode = "abort";
          try {{
            await mod.fetchJsonWithTimeout("/api/patients", {{ timeoutMs: 250 }});
          }} catch (e) {{
            abortErr = e.message;
          }}
          const sAbort = mod.dashboardState.getState();

          let emptyStayErr = null;
          try {{
            await mod.fetchPatientTelemetry("");
          }} catch (e) {{
            emptyStayErr = e.message;
          }}

          console.log(JSON.stringify({{
            urls: calls.map(c => `${{c.method}} ${{c.url}}`),
            p1Url: p1.url,
            p2Url: p2.url,
            p3Url: p3.url,
            p4Url: p4.url,
            p5Url: p5.url,
            p6Url: p6.url,
            apiErrorAfterOk: s1.apiError,
            lastEndpointAfterOk: s1.lastApiEndpoint,
            httpErr,
            storeApiErrorHttp: sErr.apiError,
            abortErr,
            storeApiErrorAbort: sAbort.apiError,
            emptyStayErr,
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
        self.assertEqual(res["p1Url"], "/api/patients")
        self.assertEqual(res["p2Url"], "/api/patient/30001")
        self.assertEqual(res["p3Url"], "/api/adaptive/recommend")
        self.assertEqual(res["p4Url"], "/api/benchmark")
        self.assertEqual(res["p5Url"], "/api/action/log")
        self.assertEqual(res["p6Url"], "/api/simulation/run")
        self.assertIsNone(res["apiErrorAfterOk"])
        self.assertEqual(res["lastEndpointAfterOk"], "/api/patients")
        self.assertIn("500", res["httpErr"])
        self.assertIn("500", res["storeApiErrorHttp"])
        self.assertIn("timed out", res["abortErr"])
        self.assertIn("timed out", res["storeApiErrorAbort"])
        self.assertIn("stayId is required", res["emptyStayErr"])


if __name__ == "__main__":
    unittest.main()
