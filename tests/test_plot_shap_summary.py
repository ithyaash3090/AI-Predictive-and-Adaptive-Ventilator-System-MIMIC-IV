"""
Unit tests for scripts/plot_shap_summary.py (Week 7 Task 7.9, Issue #180).
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_shap_summary import (  # noqa: E402
    compute_shap_values,
    export_shap_summary_json,
    rank_shap_predictors,
    render_shap_summary,
)
from src.models.trainer import LightGBMEstimatorWrapper  # noqa: E402


class TestPlotShapSummary(unittest.TestCase):
    """Tests SHAP/fallback computation, ranking order, and PNG/JSON export."""

    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        self.X = rng.normal(size=(120, 4))
        self.feature_names = ["pf_ratio", "fio2", "spo2", "noise"]
        logits = 2.5 * self.X[:, 0] - 1.5 * self.X[:, 1]
        self.y = (logits > 0.0).astype(int)

    def test_lightgbm_shap_and_ranking_order(self) -> None:
        model = LightGBMEstimatorWrapper(random_state=42)
        model.fit(self.X, self.y)

        shap_mat, method_used = compute_shap_values(model, self.X, self.y, random_state=42)
        self.assertEqual(shap_mat.shape, self.X.shape)
        self.assertIn(method_used, ("shap.TreeExplainer", "lightgbm_pred_contrib"))

        rankings = rank_shap_predictors(shap_mat, self.feature_names, top_n=None)
        self.assertEqual(len(rankings), 4)
        mean_abs_vals = [r["mean_abs_shap"] for r in rankings]
        self.assertEqual(mean_abs_vals, sorted(mean_abs_vals, reverse=True))
        self.assertIn(rankings[0]["feature"], ("pf_ratio", "fio2"))
        self.assertAlmostEqual(sum(r["share_pct"] for r in rankings), 100.0, delta=0.2)

    def test_deterministic_permutation_fallback_for_rf(self) -> None:
        rf = RandomForestClassifier(n_estimators=20, max_depth=4, random_state=42)
        rf.fit(self.X, self.y)

        shap_mat, method_used = compute_shap_values(rf, self.X, self.y, random_state=42)
        self.assertEqual(shap_mat.shape, self.X.shape)
        self.assertIn(method_used, ("shap.TreeExplainer", "permutation_fallback"))

        rankings = rank_shap_predictors(shap_mat, self.feature_names, top_n=3)
        self.assertEqual(len(rankings), 3)
        self.assertEqual(rankings[0]["rank"], 1)

    def test_png_and_json_export_and_close(self) -> None:
        model = LightGBMEstimatorWrapper(random_state=42)
        model.fit(self.X, self.y)
        shap_mat, method_used = compute_shap_values(model, self.X, self.y, random_state=42)
        rankings = rank_shap_predictors(shap_mat, self.feature_names, top_n=4)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            png_path = render_shap_summary(
                shap_matrix=shap_mat,
                X=self.X,
                feature_names=self.feature_names,
                rankings=rankings,
                output_path=tmp / "shap_summary.png",
                method_used=method_used,
                metadata={"n_rows": len(self.X)},
                dpi=150,
            )
            json_path = export_shap_summary_json(
                rankings=rankings,
                method_used=method_used,
                metadata={"n_rows": len(self.X)},
                output_json=tmp / "shap_summary.json",
            )
            self.assertTrue(png_path.is_file())
            self.assertGreater(png_path.stat().st_size, 1000)
            self.assertEqual(plt.get_fignums(), [])

            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["method_used"], method_used)
            self.assertEqual(len(loaded["top_predictors"]), 4)


if __name__ == "__main__":
    unittest.main()
