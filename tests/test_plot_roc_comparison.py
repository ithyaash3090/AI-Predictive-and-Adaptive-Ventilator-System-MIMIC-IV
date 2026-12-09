"""
Unit tests for comparative ROC curves script (scripts/plot_roc_comparison.py).

Verifies:
- 5-fold GroupKFold OOF ROC curve generation for Logistic Regression (L2) vs Random Forest
- AUROC computation bounds and curve point monotonicity
- PNG image creation with plt.close('all') handle cleanup
- End-to-end execution returning exit code 0
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_roc_comparison import (
    generate_oof_roc_comparison,
    render_roc_comparison,
    run_roc_comparison,
)


class TestPlotROCComparison(unittest.TestCase):
    """Test suite for comparative ROC curve generation and PNG export."""

    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        rows = []
        # 10 distinct patients, 8 hourly rows each -> separable physiological signal
        for subj in range(1, 11):
            for hr in range(8):
                is_pos = 1 if (subj % 2 == 0 and hr >= 4) else 0
                rows.append({
                    "subject_id": subj,
                    "stay_id": subj * 100,
                    "hour_from_intime": hr,
                    "spo2": (86.0 if is_pos else 98.0) + rng.normal(0, 1.0),
                    "respiratory_rate": (30.0 if is_pos else 16.0) + rng.normal(0, 1.5),
                    "pf_ratio": (140.0 if is_pos else 340.0) + rng.normal(0, 15.0),
                    "driving_pressure": (20.0 if is_pos else 10.0) + rng.normal(0, 1.0),
                    "target_deterioration_lead": is_pos,
                })
        self.synthetic_df = pd.DataFrame(rows)
        self.feature_cols = ["spo2", "respiratory_rate", "pf_ratio", "driving_pressure"]

    def test_generate_oof_roc_comparison_and_auroc(self) -> None:
        """Verifies OOF ROC curves and AUROC scores for Logistic Regression and Random Forest."""
        roc_results, metadata = generate_oof_roc_comparison(
            df=self.synthetic_df,
            feature_cols=self.feature_cols,
            n_splits=5,
            random_state=42,
        )

        self.assertEqual(metadata["n_rows"], 80)
        self.assertEqual(metadata["n_patients"], 10)
        self.assertIn("Logistic Regression (L2)", roc_results)
        self.assertIn("Random Forest", roc_results)

        for model_name, res in roc_results.items():
            self.assertIsNotNone(res["auroc"], f"{model_name} AUROC should not be None")
            self.assertGreater(res["auroc"], 0.80)
            self.assertLessEqual(res["auroc"], 1.0)
            self.assertEqual(res["fpr"][0], 0.0)
            self.assertEqual(res["tpr"][-1], 1.0)
            self.assertTrue(np.all(np.diff(res["fpr"]) >= 0))
            self.assertTrue(np.all(np.diff(res["tpr"]) >= 0))

    def test_render_roc_comparison_png_and_close(self) -> None:
        """Verifies clean PNG generation and that plt.close('all') leaves zero open figures."""
        roc_results, metadata = generate_oof_roc_comparison(
            df=self.synthetic_df,
            feature_cols=self.feature_cols,
            n_splits=5,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "roc_comparison.png"
            res_path = render_roc_comparison(roc_results, output_path=out_png, metadata=metadata, dpi=100)
            self.assertEqual(res_path, out_png)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 5000)

            with open(out_png, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")

            self.assertEqual(len(plt.get_fignums()), 0)

    def test_end_to_end_on_cohort(self) -> None:
        """Verifies end-to-end execution on respiratory_cohort.csv exits 0."""
        cohort_file = PROJECT_ROOT / "outputs" / "respiratory_cohort.csv"
        if not cohort_file.is_file():
            self.skipTest(f"Respiratory cohort CSV not found at {cohort_file}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "e2e_roc_comparison.png"
            code = run_roc_comparison(
                cohort_path=cohort_file,
                output_png=out_png,
                dpi=100,
                quiet=True,
            )
            self.assertEqual(code, 0)
            self.assertTrue(out_png.is_file())
            self.assertEqual(len(plt.get_fignums()), 0)


if __name__ == "__main__":
    unittest.main()
