"""Unit tests for Week 7 Task 7.6: Dynamic benchmark tab rendering and chart cleanup."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
JS_PATH = REPO_ROOT / "src" / "web" / "static" / "dashboard.js"
HTML_PATH = REPO_ROOT / "src" / "web" / "templates" / "dashboard.html"


class TestDynamicBenchmarkUI(unittest.TestCase):
    """Validates benchmark metric rendering, null-safe fallbacks, and chart cleanup."""

    def test_dom_hooks_and_js_exports_present(self):
        """Verifies benchmark DOM containers and exported JS helpers exist."""
        html = HTML_PATH.read_text(encoding="utf-8")
        js = JS_PATH.read_text(encoding="utf-8")

        for dom_id in ("benchmark-table-body", "roc-chart", "feature-importance-bars"):
            self.assertIn(f'id="{dom_id}"', html)

        for symbol in (
            "formatBenchmarkMetric",
            "formatMetricWithStd",
            "getAvailableBenchmarkModels",
            "findTopBenchmarkModel",
            "cleanupBenchmarkCharts",
            "renderBenchmarkFallback",
            "renderBenchmarkTable",
            "renderRocChart",
            "renderFeatureImportance",
            "loadBenchmarks",
        ):
            self.assertIn(symbol, js)

    def test_rendering_helpers_fallbacks_and_chart_cleanup_via_node(self):
        """Executes dashboard.js benchmark helpers in Node to verify behavior and cleanup."""
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("Node.js runtime not available in PATH")

        script = f"""
        const elements = {{
          "benchmark-table-body": {{
            innerHTML: "",
            children: [],
            appendChild(child) {{ this.children.push(child); }},
          }},
          "feature-importance-bars": {{
            innerHTML: "",
            children: [],
            appendChild(child) {{ this.children.push(child); }},
          }},
          "roc-chart": {{
            getContext: () => ({{}}),
          }},
        }};
        global.document = {{
          getElementById: (id) => elements[id] || null,
          createElement: (tag) => ({{ tag, innerHTML: "", className: "" }}),
          addEventListener: () => {{}},
        }};
        let destroyCount = 0;
        let chartInstances = 0;
        global.Chart = function(ctx, cfg) {{
          chartInstances += 1;
          this.cfg = cfg;
          this.destroy = () => {{ destroyCount += 1; }};
        }};

        const mod = require({json.dumps(str(JS_PATH))});

        const payload = {{
          "LightGBM": {{
            auroc: 0.9123,
            auroc_std: 0.012,
            auprc: 0.81,
            sensitivity: 0.85,
            specificity: 0.94,
            precision: null,
            f1: 0.78,
            brier: 0.09,
            brier_calibrated: 0.075,
            roc_curve: {{ fpr: [0, 0.2, 1], tpr: [0, 0.85, 1] }},
          }},
          "CustomNet": {{
            auroc: 0.88,
            auprc: 0.75,
            sensitivity: 0.8,
            specificity: 0.9,
            f1: 0.72,
            brier: 0.11,
            roc_curve: {{ fpr: [0, 0.5, 1], tpr: [0, 0.8, 1] }},
          }},
          "top_features": [
            {{ feature: "spo2_min", importance: 0.42 }},
            {{ feature: "driving_pressure", importance: 0.21 }},
          ],
        }};

        const models = mod.getAvailableBenchmarkModels(payload);
        const topModel = mod.findTopBenchmarkModel(payload, models);
        mod.renderBenchmarkTable(payload);
        const rowHtml = elements["benchmark-table-body"].children.map(r => r.innerHTML);

        // Render ROC twice and confirm prior Chart instance was destroyed
        mod.renderRocChart(payload);
        mod.renderRocChart(payload);
        const rocDestroyedAfterSecondRender = destroyCount;

        // Seed a fake featureImportanceChart and verify renderFeatureImportance destroys it
        mod.dashboardState.setState({{
          charts: {{
            featureImportanceChart: {{ destroy: () => {{ destroyCount += 10; }} }},
          }},
        }});
        mod.renderFeatureImportance(payload.top_features);

        // Verify fallback on empty/error payload
        mod.renderBenchmarkFallback("API failed");
        const fallbackHtml = elements["benchmark-table-body"].innerHTML;

        console.log(JSON.stringify({{
          models,
          topModel,
          rowCount: rowHtml.length,
          hasTopBadge: rowHtml[0].includes("TOP"),
          hasNullPrecFallback: rowHtml[0].includes("--"),
          hasCalibratedBrier: rowHtml[0].includes("0.0750") && rowHtml[0].includes("(cal)"),
          fmtNull: mod.formatBenchmarkMetric(undefined),
          fmtStdNull: mod.formatMetricWithStd(0.9, null, 2),
          rocDestroyedAfterSecondRender,
          totalDestroyWithFeatureChart: destroyCount,
          chartInstances,
          fallbackHtml,
          featBarsCount: elements["feature-importance-bars"].children.length,
        }}));
        """
        proc = subprocess.run(
            [node_bin, "-e", script],
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout.strip())
        self.assertEqual(res["models"], ["LightGBM", "CustomNet"])
        self.assertEqual(res["topModel"], "LightGBM")
        self.assertEqual(res["rowCount"], 2)
        self.assertTrue(res["hasTopBadge"])
        self.assertTrue(res["hasNullPrecFallback"])
        self.assertTrue(res["hasCalibratedBrier"])
        self.assertEqual(res["fmtNull"], "--")
        self.assertEqual(res["fmtStdNull"], "0.90")
        self.assertEqual(res["rocDestroyedAfterSecondRender"], 1)
        self.assertEqual(res["totalDestroyWithFeatureChart"], 12)
        self.assertEqual(res["chartInstances"], 2)
        self.assertIn("API failed", res["fallbackHtml"])


if __name__ == "__main__":
    unittest.main()
