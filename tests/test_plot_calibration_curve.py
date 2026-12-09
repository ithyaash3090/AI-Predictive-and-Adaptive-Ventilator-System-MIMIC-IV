"""
Unit tests for Brier calibration scores and reliability curves
(scripts/plot_calibration_curve.py).

Verifies:
- Exact Brier score math (perfect calibration = 0.0, known errors)
- Bin counts sum to n_samples and reliability curve arrays align
- Multi-model calibration comparison
- PNG creation with plt.close('all') cleanup, JSON export, and zero-emoji Markdown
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_calibration_curve import (
    compare_model_calibrations,
    compute_calibration_data,
    export_calibration_json,
    generate_calibration_markdown,
    render_calibration_curves,
    run_calibration_analysis,
)
from run_quality_checks import EMOJI_PATTERN


class TestPlotCalibrationCurve(unittest.TestCase):
    """Test suite for Brier score math, bin counts, and reliability plot creation."""

    def test_brier_score_math_and_bin_counts(self) -> None:
        """Verifies exact Brier score calculation and bin count conservation."""
        y_true = [0, 0, 0, 1, 1, 1]
        y_prob = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        expected_brier = float(np.mean((np.asarray(y_prob) - np.asarray(y_true)) ** 2))

        cal = compute_calibration_data(y_true, y_prob, n_bins=5)
        self.assertAlmostEqual(cal["brier_score"], expected_brier, places=6)
        self.assertEqual(cal["n_samples"], 6)
        self.assertEqual(cal["n_positive"], 3)
        self.assertEqual(sum(cal["bin_counts"]), 6)
        self.assertEqual(len(cal["bin_counts"]), 5)
        self.assertEqual(len(cal["mean_predicted_value"]), len(cal["fraction_of_positives"]))

        # Perfect calibration yields Brier = 0.0
        perf = compute_calibration_data([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0], n_bins=5)
        self.assertAlmostEqual(perf["brier_score"], 0.0, places=6)

    def test_compare_render_and_exports(self) -> None:
        """Verifies multi-model comparison, PNG creation, plt.close('all'), JSON, and Markdown."""
        y_true = [0, 0, 0, 0, 1, 1, 1, 1]
        model_probs = {
            "ModelA": np.array([0.05, 0.15, 0.25, 0.35, 0.65, 0.75, 0.85, 0.95]),
            "ModelB": np.array([0.20, 0.30, 0.40, 0.45, 0.55, 0.60, 0.70, 0.80]),
        }
        cal_results = compare_model_calibrations(y_true, model_probs, n_bins=5)
        self.assertLess(cal_results["ModelA"]["brier_score"], cal_results["ModelB"]["brier_score"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "calibration.png"
            out_json = Path(tmp_dir) / "calibration.json"
            out_md = Path(tmp_dir) / "calibration.md"

            render_calibration_curves(cal_results, output_path=out_png, model_probs=model_probs, dpi=100)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 5000)
            with open(out_png, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
            self.assertEqual(len(plt.get_fignums()), 0)

            export_calibration_json(cal_results, output_path=out_json)
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("ModelA", parsed["models"])

            md_text = generate_calibration_markdown(cal_results, output_path=out_md)
            self.assertTrue(out_md.is_file())
            self.assertEqual(EMOJI_PATTERN.findall(md_text), [])
            self.assertIn("Brier Score", md_text)

    def test_end_to_end_on_cohort(self) -> None:
        """Verifies end-to-end execution on respiratory_cohort.csv exits 0."""
        cohort_file = PROJECT_ROOT / "outputs" / "respiratory_cohort.csv"
        if not cohort_file.is_file():
            self.skipTest(f"Respiratory cohort CSV not found at {cohort_file}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "e2e_cal.png"
            out_json = Path(tmp_dir) / "e2e_cal.json"
            out_md = Path(tmp_dir) / "e2e_cal.md"
            code = run_calibration_analysis(
                cohort_path=cohort_file,
                output_png=out_png,
                output_json=out_json,
                output_md=out_md,
                dpi=100,
                quiet=True,
            )
            self.assertEqual(code, 0)
            self.assertTrue(out_png.is_file())
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            self.assertEqual(len(plt.get_fignums()), 0)


if __name__ == "__main__":
    unittest.main()
