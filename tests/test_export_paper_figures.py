"""
Unit tests for scripts/export_paper_figures.py (Week 10 Task 10.9, Issue #251).
"""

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

from export_paper_figures import (  # noqa: E402
    FIGURE_BASENAMES,
    export_figure_pair,
    validate_png_header,
    validate_svg_header,
)
from plot_calibration_curve import compare_model_calibrations, render_calibration_curves  # noqa: E402
from plot_roc_comparison import render_roc_comparison  # noqa: E402
from plot_shap_summary import rank_shap_predictors, render_shap_summary  # noqa: E402
from plot_simulation_comparison import extract_simulation_trajectories, render_simulation_comparison  # noqa: E402
from src.adaptive.simulator import RespiratorySimulator  # noqa: E402


class TestExportPaperFigures(unittest.TestCase):
    """Verifies 300-DPI PNG + SVG vector exports, headers, and plt.close('all')."""

    def test_header_validators_reject_invalid_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            empty_png = tmp / "empty.png"
            empty_png.write_bytes(b"")
            self.assertFalse(validate_png_header(empty_png))

            bad_png = tmp / "bad.png"
            bad_png.write_bytes(b"NOTAPNG")
            self.assertFalse(validate_png_header(bad_png))

            bad_svg = tmp / "bad.svg"
            bad_svg.write_text("<html>not svg</html>", encoding="utf-8")
            self.assertFalse(validate_svg_header(bad_svg))

    def test_export_all_four_figures_png_and_svg_in_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "figures"

            # 1. ROC comparison
            roc_results = {
                "Logistic Regression (L2)": {"fpr": [0.0, 0.2, 1.0], "tpr": [0.0, 0.8, 1.0], "auroc": 0.85},
                "Random Forest": {"fpr": [0.0, 0.1, 1.0], "tpr": [0.0, 0.9, 1.0], "auroc": 0.92},
            }
            roc_info = export_figure_pair(render_roc_comparison, out_dir, "roc_comparison", dpi=300, roc_results=roc_results)
            self.assertTrue(roc_info["png_valid"])
            self.assertTrue(roc_info["svg_valid"])

            # 2. Calibration curve
            y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1])
            probs = {"Random Forest": np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.2, 0.85, 0.15, 0.95])}
            cal_res = compare_model_calibrations(y_true, probs, n_bins=5)
            cal_info = export_figure_pair(
                render_calibration_curves,
                out_dir,
                "calibration_curve",
                dpi=300,
                calibration_results=cal_res,
                model_probs=probs,
            )
            self.assertTrue(cal_info["png_valid"])
            self.assertTrue(cal_info["svg_valid"])

            # 3. SHAP summary
            rng = np.random.default_rng(7)
            X = rng.normal(size=(30, 3))
            shap_mat = rng.normal(size=(30, 3))
            feats = ["pf_ratio", "sf_ratio", "rox_index"]
            ranks = rank_shap_predictors(shap_mat, feats, top_n=3)
            shap_info = export_figure_pair(
                render_shap_summary,
                out_dir,
                "shap_summary",
                dpi=300,
                shap_matrix=shap_mat,
                X=X,
                feature_names=feats,
                rankings=ranks,
                method_used="test_shap",
            )
            self.assertTrue(shap_info["png_valid"])
            self.assertTrue(shap_info["svg_valid"])

            # 4. 24h simulation comparison
            sim_res = RespiratorySimulator().run_comparative_simulation(total_steps=24)
            sim_df, sim_metrics = extract_simulation_trajectories(sim_res)
            sim_info = export_figure_pair(
                render_simulation_comparison,
                out_dir,
                "simulation_comparison_24h",
                dpi=300,
                df=sim_df,
                metrics=sim_metrics,
            )
            self.assertTrue(sim_info["png_valid"])
            self.assertTrue(sim_info["svg_valid"])

            self.assertEqual(plt.get_fignums(), [])

    def test_committed_outputs_figures_valid(self) -> None:
        fig_dir = PROJECT_ROOT / "outputs" / "figures"
        for name in FIGURE_BASENAMES:
            self.assertTrue(validate_png_header(fig_dir / f"{name}.png"), f"Missing/invalid PNG for {name}")
            self.assertTrue(validate_svg_header(fig_dir / f"{name}.svg"), f"Missing/invalid SVG for {name}")


if __name__ == "__main__":
    unittest.main()
