"""
Unit tests for Gini and gain-based feature importance extraction & plotting
(scripts/plot_feature_importance.py).

Verifies:
- Normalization helper sums to 1.0 and handles zero/negative edge cases
- Ranking order is strictly descending with valid 1..N ranks
- Extraction from fitted RandomForest (Gini) and Pipeline wrappers
- PNG export with plt.close('all') cleanup and JSON summary export
- End-to-end execution returning exit code 0
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_feature_importance import (
    export_importance_json,
    extract_tree_importances,
    normalize_importances,
    rank_feature_importances,
    render_feature_importance_plot,
    run_feature_importance_analysis,
)


class TestPlotFeatureImportance(unittest.TestCase):
    """Test suite for feature importance extraction, normalization, ranking, and plotting."""

    def test_normalize_importances(self) -> None:
        """Verifies normalized importances sum to 1.0 and handle zero vectors."""
        norm = normalize_importances([2.0, 3.0, 5.0])
        self.assertAlmostEqual(float(np.sum(norm)), 1.0, places=6)
        self.assertAlmostEqual(norm[2], 0.5, places=6)

        zero_norm = normalize_importances([0.0, 0.0, -1.0])
        self.assertTrue(np.all(zero_norm == 0.0))

    def test_ranking_order_and_top_n(self) -> None:
        """Verifies strict descending ranking order and top_n slicing."""
        features = ["spo2", "pf_ratio", "heart_rate", "driving_pressure"]
        raw = [0.10, 0.45, 0.05, 0.40]

        ranked = rank_feature_importances(features, raw, top_n=3)
        self.assertEqual(len(ranked), 3)
        self.assertEqual(list(ranked["rank"]), [1, 2, 3])
        self.assertEqual(list(ranked["feature"]), ["pf_ratio", "driving_pressure", "spo2"])
        self.assertTrue(np.all(np.diff(ranked["normalized_importance"]) <= 0))

    def test_extract_tree_importances_and_render_png(self) -> None:
        """Verifies extraction from RandomForest Pipeline, PNG export, plt.close('all'), and JSON."""
        rng = np.random.default_rng(42)
        X = rng.normal(size=(60, 4))
        y = (X[:, 1] > 0.0).astype(int)
        features = ["f0", "f1_signal", "f2", "f3"]

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=20, random_state=42)),
        ])
        pipe.fit(X, y)

        raw = extract_tree_importances(pipe, features, importance_type="gini")
        ranked = rank_feature_importances(features, raw, top_n=4)
        self.assertEqual(ranked.iloc[0]["feature"], "f1_signal")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "fi.png"
            out_json = Path(tmp_dir) / "fi.json"

            render_feature_importance_plot({"Random Forest (Gini)": ranked}, output_path=out_png, dpi=100)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 5000)
            with open(out_png, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
            self.assertEqual(len(plt.get_fignums()), 0)

            export_importance_json({"Random Forest (Gini)": ranked}, ranked, output_path=out_json)
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("Random Forest (Gini)", parsed["models"])
            self.assertEqual(parsed["models"]["Random Forest (Gini)"][0]["feature"], "f1_signal")

    def test_end_to_end_on_cohort(self) -> None:
        """Verifies end-to-end execution on respiratory_cohort.csv exits 0."""
        cohort_file = PROJECT_ROOT / "outputs" / "respiratory_cohort.csv"
        if not cohort_file.is_file():
            self.skipTest(f"Respiratory cohort CSV not found at {cohort_file}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "e2e_fi.png"
            out_json = Path(tmp_dir) / "e2e_fi.json"
            code = run_feature_importance_analysis(
                cohort_path=cohort_file,
                output_png=out_png,
                output_json=out_json,
                top_n=10,
                dpi=100,
                quiet=True,
            )
            self.assertEqual(code, 0)
            self.assertTrue(out_png.is_file())
            self.assertTrue(out_json.is_file())
            self.assertEqual(len(plt.get_fignums()), 0)


if __name__ == "__main__":
    unittest.main()
