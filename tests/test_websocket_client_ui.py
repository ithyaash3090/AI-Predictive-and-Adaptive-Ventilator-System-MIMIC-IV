"""Unit tests for Week 10 Task 10.6: WebSocket telemetry streaming client."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
JS_PATH = REPO_ROOT / "src" / "web" / "static" / "dashboard.js"


class TestWebSocketClientUI(unittest.TestCase):
    """Validates WebSocket connection lifecycle, backoff, and live frame updates."""

    def test_websocket_helpers_and_exports_present(self):
        """Verifies WebSocket constants, lifecycle functions, and exports in dashboard.js."""
        js = JS_PATH.read_text(encoding="utf-8")

        for symbol in (
            "WS_TELEMETRY_PATH",
            "/ws/telemetry",
            "buildTelemetryWebSocketUrl",
            "computeWsReconnectDelayMs",
            "applyTelemetryStreamFrame",
            "connectTelemetryWebSocket",
            "disconnectTelemetryWebSocket",
        ):
            self.assertIn(symbol, js)

    def test_websocket_lifecycle_backoff_and_frame_updates_via_node(self):
        """Executes WebSocket client helpers in Node with mocked WebSocket and DOM."""
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("Node.js runtime not available in PATH")

        script = f"""
        const elements = {{
          "val-spo2": {{ innerHTML: "", style: {{}} }},
          "val-fio2": {{ innerHTML: "", style: {{}} }},
          "val-peep": {{ innerHTML: "", style: {{}} }},
          "val-dp": {{ innerHTML: "", style: {{}} }},
          "val-vt": {{ innerHTML: "", style: {{}} }},
          "val-vt-kg": {{ innerText: "" }},
          "val-rr": {{ innerHTML: "", style: {{}} }},
          "val-rox": {{ innerHTML: "", style: {{}} }},
          "val-map": {{ innerHTML: "", style: {{}} }},
          "risk-score-display": {{ innerText: "", style: {{}} }},
          "risk-circle-prog": {{ style: {{}}, attrs: {{}}, setAttribute(k, v) {{ this.attrs[k] = v; }} }},
          "risk-level-badge": {{ className: "", innerText: "" }},
          "clinical-alarm-banner": {{ className: "alarm-banner alarm-hidden", attrs: {{}}, setAttribute(k, v) {{ this.attrs[k] = v; }} }},
          "alarm-banner-severity": {{ innerText: "" }},
          "alarm-banner-message": {{ innerText: "" }},
          "toast": {{ classList: {{ add: () => {{}}, remove: () => {{}} }}, setAttribute: () => {{}} }},
          "toast-message": {{ innerText: "" }},
        }};
        global.document = {{
          getElementById: (id) => elements[id] || null,
          querySelector: () => null,
          addEventListener: () => {{}},
        }};

        let createdSockets = [];
        global.WebSocket = function(url) {{
          this.url = url;
          this.closed = false;
          this.close = () => {{ this.closed = true; }};
          createdSockets.push(this);
        }};

        const mod = require({json.dumps(str(JS_PATH))});

        const wsHttp = mod.buildTelemetryWebSocketUrl({{ protocol: "http:", host: "icu.local:8000" }});
        const wsHttps = mod.buildTelemetryWebSocketUrl({{ protocol: "https:", host: "icu.example.org" }});
        const delays = [0, 1, 2, 10].map(a => mod.computeWsReconnectDelayMs(a));

        mod.dashboardState.setState({{ currentStayId: "30001" }});
        const sock = mod.connectTelemetryWebSocket("ws://localhost:8000/ws/telemetry");
        const statusConnecting = mod.dashboardState.getState().wsStatus;

        sock.onopen();
        const statusConnected = mod.dashboardState.getState().wsStatus;

        sock.onmessage({{
          data: JSON.stringify({{
            stay_id: "30001",
            predicted_risk_xgb: 0.82,
            vitals: {{
              spo2: 87.5,
              fio2: 0.65,
              peep: 10.0,
              driving_pressure: 16.5,
              tidal_volume: 420,
              respiratory_rate: 24,
              rox_index: 4.1,
              mean_arterial_pressure: 72,
            }},
          }}),
        }});

        const spo2Html = elements["val-spo2"].innerHTML;
        const dpColor = elements["val-dp"].style.color;
        const riskText = elements["risk-score-display"].innerText;
        const alarmBannerClass = elements["clinical-alarm-banner"].className;
        const alarmSeverity = elements["alarm-banner-severity"].innerText;

        // Unexpected close triggers reconnect backoff state
        sock.onclose();
        const statusReconnecting = mod.dashboardState.getState().wsStatus;
        const reconnectAttempts = mod.dashboardState.getState().wsReconnectAttempts;

        // Manual disconnect clears reconnect timer and resets state
        mod.disconnectTelemetryWebSocket();
        const statusDisconnected = mod.dashboardState.getState().wsStatus;

        console.log(JSON.stringify({{
          wsHttp,
          wsHttps,
          delays,
          statusConnecting,
          statusConnected,
          spo2Html,
          dpColor,
          riskText,
          alarmBannerClass,
          alarmSeverity,
          statusReconnecting,
          reconnectAttempts,
          statusDisconnected,
        }}));
        """
        proc = subprocess.run(
            [node_bin, "-e", script],
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout.strip())
        self.assertEqual(res["wsHttp"], "ws://icu.local:8000/ws/telemetry")
        self.assertEqual(res["wsHttps"], "wss://icu.example.org/ws/telemetry")
        self.assertEqual(res["delays"], [1000, 2000, 4000, 30000])
        self.assertEqual(res["statusConnecting"], "connecting")
        self.assertEqual(res["statusConnected"], "connected")
        self.assertIn("87.5", res["spo2Html"])
        self.assertEqual(res["dpColor"], "var(--accent-crimson)")
        self.assertEqual(res["riskText"], "82%")
        self.assertIn("alarm-banner-critical", res["alarmBannerClass"])
        self.assertEqual(res["alarmSeverity"], "CRITICAL ALARM")
        self.assertEqual(res["statusReconnecting"], "reconnecting")
        self.assertEqual(res["reconnectAttempts"], 1)
        self.assertEqual(res["statusDisconnected"], "disconnected")


if __name__ == "__main__":
    unittest.main()
