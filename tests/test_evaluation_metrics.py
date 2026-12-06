"""
Unit tests for ROC curve and Precision-Recall curve generator module
(scripts/evaluation_metrics.py).

Verifies:
- ROC curve points (FPR, TPR, thresholds) and AUROC math
- Precision-Recall curve points (precision, recall, thresholds) and AUPRC math
- Multi-model curve comparison helper
- Edge cases: single-class y_true, empty arrays, length mismatch, NaN filtering
- PNG plot rendering with plt.close('all') cleanup and JSON summary export
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluation_metrics import (
    compare_model_curves,
    compute_pr_curve_data,
    compute_roc_curve_data,
    export_curves_json,
    render_roc_pr_curves,
)


class TestEvaluationMetrics(unittest.TestCase):
    """Test suite for ROC/PR curve computation, rendering, and JSON export."""

    def test_perfect_separation_roc_and_pr(self) -> None:
        """Verifies AUROC = 1.0 and AUPRC = 1.0 on perfectly separable scores."""
        y_true = [0, 0, 0, 1, 1, 1]
        y_score = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]

        roc_d = compute_roc_curve_data(y_true, y_score)
        pr_d = compute_pr_curve_data(y_true, y_score)

        self.assertAlmostEqual(roc_d["auroc"], 1.0, places=6)
        self.assertEqual(roc_d["n_samples"], 6)
        self.assertEqual(roc_d["n_positive"], 3)
        self.assertEqual(roc_d["n_negative"], 3)
        self.assertFalse(roc_d["single_class"])
        self.assertEqual(roc_d["fpr"][0], 0.0)
        self.assertEqual(roc_d["tpr"][-1], 1.0)

        self.assertAlmostEqual(pr_d["auprc"], 1.0, places=6)
        self.assertAlmostEqual(pr_d["baseline_prevalence"], 0.5, places=6)
        self.assertFalse(pr_d["single_class"])

    def test_inverted_predictions_auroc_zero(self) -> None:
        """Verifies completely inverted scores yield AUROC = 0.0."""
        y_true = [0, 0, 1, 1]
        y_score = [0.9, 0.8, 0.2, 0.1]

        roc_d = compute_roc_curve_data(y_true, y_score)
        self.assertAlmostEqual(roc_d["auroc"], 0.0, places=6)

    def test_single_class_and_nan_edge_cases(self) -> None:
        """Verifies graceful single-class handling and NaN filtering."""
        y_true_all_zero = [0, 0, 0, 0]
        y_score = [0.1, 0.2, 0.3, 0.4]

        roc_d = compute_roc_curve_data(y_true_all_zero, y_score)
        pr_d = compute_pr_curve_data(y_true_all_zero, y_score)
        self.assertIsNone(roc_d["auroc"])
        self.assertTrue(roc_d["single_class"])
        self.assertEqual(pr_d["auprc"], 0.0)
        self.assertTrue(pr_d["single_class"])

        # NaN pair filtered cleanly
        roc_nan = compute_roc_curve_data([0, 1, 0, 1], [0.1, 0.9, np.nan, 0.8])
        self.assertEqual(roc_nan["n_samples"], 3)
        self.assertAlmostEqual(roc_nan["auroc"], 1.0, places=6)

    def test_invalid_inputs_raise_value_error(self) -> None:
        """Verifies empty arrays or mismatched lengths raise ValueError."""
        with self.assertRaises(ValueError):
            compute_roc_curve_data([], [])
        with self.assertRaises(ValueError):
            compute_roc_curve_data([0, 1], [0.5])

    def test_compare_render_and_export_json(self) -> None:
        """Verifies multi-model comparison, PNG rendering, plt.close('all'), and JSON export."""
        y_true = [0, 0, 0, 1, 1, 1]
        model_scores = {
            "LightGBM": [0.05, 0.15, 0.25, 0.75, 0.85, 0.95],
            "LogisticRegression": [0.20, 0.45, 0.40, 0.55, 0.70, 0.80],
        }
        comparison = compare_model_curves(y_true, model_scores)
        self.assertIn("LightGBM", comparison)
        self.assertIn("LogisticRegression", comparison)
        self.assertGreaterEqual(comparison["LightGBM"]["auroc"], comparison["LogisticRegression"]["auroc"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "curves.png"
            out_json = Path(tmp_dir) / "curves.json"

            render_roc_pr_curves(comparison, output_path=out_png, dpi=100)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 5000)
            with open(out_png, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
            self.assertEqual(len(plt.get_fignums()), 0)

            export_curves_json(comparison, output_path=out_json, include_curve_points=True)
            self.assertTrue(out_json.is_file())
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("models", parsed)
            self.assertAlmostEqual(parsed["models"]["LightGBM"]["auroc"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
