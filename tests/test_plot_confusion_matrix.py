"""
Unit tests for confusion matrix plotting & threshold sensitivity script
(scripts/plot_confusion_matrix.py).

Verifies:
- Confusion matrix counts (TP, FP, TN, FN) and metrics (Sensitivity, Specificity, PPV)
  across custom probability thresholds
- Threshold sweep DataFrame generation
- Edge-case and invalid threshold validation
- PNG creation with plt.close('all') cleanup and zero-emoji Markdown report
- End-to-end execution returning exit code 0
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_confusion_matrix import (
    compute_confusion_metrics,
    compute_threshold_sweep,
    generate_markdown_report,
    render_confusion_matrix_figure,
    run_confusion_matrix_analysis,
)
from run_quality_checks import EMOJI_PATTERN


class TestPlotConfusionMatrix(unittest.TestCase):
    """Test suite for confusion matrix counts, threshold sweeps, and PNG export."""

    def setUp(self) -> None:
        self.y_true = [0, 0, 0, 0, 1, 1, 1, 1]
        self.y_score = [0.1, 0.2, 0.4, 0.6, 0.3, 0.5, 0.8, 0.9]

    def test_confusion_counts_at_custom_thresholds(self) -> None:
        """Verifies TP, FP, TN, FN, Sensitivity, Specificity, PPV at custom thresholds."""
        # At threshold = 0.5: pred = [0,0,0,1, 0,1,1,1] -> TP=3, FP=1, TN=3, FN=1
        m50 = compute_confusion_metrics(self.y_true, self.y_score, threshold=0.5)
        self.assertEqual(m50["tp"], 3)
        self.assertEqual(m50["fp"], 1)
        self.assertEqual(m50["tn"], 3)
        self.assertEqual(m50["fn"], 1)
        self.assertAlmostEqual(m50["sensitivity"], 0.75, places=4)
        self.assertAlmostEqual(m50["specificity"], 0.75, places=4)
        self.assertAlmostEqual(m50["ppv"], 0.75, places=4)

        # At threshold = 0.35: pred = [0,0,1,1, 0,1,1,1] -> TP=3, FP=2, TN=2, FN=1
        m35 = compute_confusion_metrics(self.y_true, self.y_score, threshold=0.35)
        self.assertEqual(m35["tp"], 3)
        self.assertEqual(m35["fp"], 2)
        self.assertEqual(m35["tn"], 2)
        self.assertEqual(m35["fn"], 1)

        # At threshold = 0.75: pred = [0,0,0,0, 0,0,1,1] -> TP=2, FP=0, TN=4, FN=2
        m75 = compute_confusion_metrics(self.y_true, self.y_score, threshold=0.75)
        self.assertEqual(m75["tp"], 2)
        self.assertEqual(m75["fp"], 0)
        self.assertEqual(m75["tn"], 4)
        self.assertEqual(m75["fn"], 2)
        self.assertAlmostEqual(m75["ppv"], 1.0, places=4)

    def test_threshold_sweep_and_invalid_inputs(self) -> None:
        """Verifies threshold sweep table and ValueError on invalid thresholds."""
        sweep_df = compute_threshold_sweep(self.y_true, self.y_score, thresholds=[0.2, 0.5, 0.8])
        self.assertEqual(len(sweep_df), 3)
        self.assertEqual(list(sweep_df["threshold"]), [0.2, 0.5, 0.8])

        with self.assertRaises(ValueError):
            compute_confusion_metrics(self.y_true, self.y_score, threshold=1.5)
        with self.assertRaises(ValueError):
            compute_confusion_metrics([], [], threshold=0.5)

    def test_png_creation_and_markdown_report(self) -> None:
        """Verifies PNG creation, plt.close('all') cleanup, and zero-emoji Markdown."""
        metrics = compute_confusion_metrics(self.y_true, self.y_score, threshold=0.5)
        sweep_df = compute_threshold_sweep(self.y_true, self.y_score)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "cm.png"
            out_md = Path(tmp_dir) / "cm.md"

            render_confusion_matrix_figure(metrics, sweep_df, output_path=out_png, dpi=100)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 5000)
            with open(out_png, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
            self.assertEqual(len(plt.get_fignums()), 0)

            md_text = generate_markdown_report(metrics, sweep_df, output_path=out_md)
            self.assertTrue(out_md.is_file())
            self.assertEqual(EMOJI_PATTERN.findall(md_text), [])
            self.assertIn("Threshold Sensitivity Sweep", md_text)

    def test_end_to_end_on_predictions_csv(self) -> None:
        """Verifies end-to-end execution on predicted_respiratory_cohort.csv exits 0."""
        pred_csv = PROJECT_ROOT / "outputs" / "predicted_respiratory_cohort.csv"
        if not pred_csv.is_file():
            self.skipTest(f"Predicted cohort CSV not found at {pred_csv}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "e2e_cm.png"
            out_md = Path(tmp_dir) / "e2e_cm.md"
            code = run_confusion_matrix_analysis(
                predictions_csv=pred_csv,
                threshold=0.5,
                output_png=out_png,
                output_md=out_md,
                dpi=100,
                quiet=True,
            )
            self.assertEqual(code, 0)
            self.assertTrue(out_png.is_file())
            self.assertTrue(out_md.is_file())
            self.assertEqual(len(plt.get_fignums()), 0)


if __name__ == "__main__":
    unittest.main()
