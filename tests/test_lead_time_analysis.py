"""
Unit tests for scripts/lead_time_analysis.py (Week 7 Task 7.1, Issue #172).
"""

import json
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

from lead_time_analysis import (  # noqa: E402
    compute_stay_lead_times,
    export_lead_time_summary,
    render_lead_time_distribution,
    summarize_lead_times,
)


class TestLeadTimeAnalysis(unittest.TestCase):
    """Tests per-stay lead-time math, edge cases, and PNG/summary export."""

    def test_compute_stay_lead_times_strict_before_onset(self) -> None:
        df = pd.DataFrame(
            [
                # Stay 101: onset at hour 10; TP alerts at hours 6 and 8 -> lead = 4.0h
                {"stay_id": 101, "hour_from_intime": 6, "instant_deterioration": 0, "target_deterioration_lead": 1},
                {"stay_id": 101, "hour_from_intime": 8, "instant_deterioration": 0, "target_deterioration_lead": 1},
                {"stay_id": 101, "hour_from_intime": 10, "instant_deterioration": 1, "target_deterioration_lead": 1},
                # Stay 102: onset at hour 12; FP at hour 5 ignored; TP at hour 11 -> lead = 1.0h
                {"stay_id": 102, "hour_from_intime": 5, "instant_deterioration": 0, "target_deterioration_lead": 0},
                {"stay_id": 102, "hour_from_intime": 11, "instant_deterioration": 0, "target_deterioration_lead": 1},
                {"stay_id": 102, "hour_from_intime": 12, "instant_deterioration": 1, "target_deterioration_lead": 1},
                # Stay 103: onset at hour 8; TP only AT onset hour 8 -> not strictly before onset
                {"stay_id": 103, "hour_from_intime": 6, "instant_deterioration": 0, "target_deterioration_lead": 1},
                {"stay_id": 103, "hour_from_intime": 8, "instant_deterioration": 1, "target_deterioration_lead": 1},
                # Stay 104: no deterioration -> excluded
                {"stay_id": 104, "hour_from_intime": 4, "instant_deterioration": 0, "target_deterioration_lead": 0},
            ]
        )
        probs = np.array([0.85, 0.90, 0.95, 0.92, 0.70, 0.99, 0.20, 0.88, 0.95])

        stay_df, n_det = compute_stay_lead_times(df, probs, threshold=0.5)
        self.assertEqual(n_det, 3)
        self.assertEqual(list(stay_df["stay_id"]), [101, 102])
        self.assertEqual(float(stay_df.loc[stay_df["stay_id"] == 101, "lead_time_hours"].iloc[0]), 4.0)
        self.assertEqual(int(stay_df.loc[stay_df["stay_id"] == 101, "tp_alert_count"].iloc[0]), 2)
        self.assertEqual(float(stay_df.loc[stay_df["stay_id"] == 102, "lead_time_hours"].iloc[0]), 1.0)

    def test_summarize_lead_times_stats(self) -> None:
        stay_df = pd.DataFrame(
            {
                "stay_id": [1, 2, 3, 4],
                "onset_hour": [10.0, 12.0, 15.0, 20.0],
                "first_alert_hour": [9.0, 10.0, 12.0, 16.0],
                "lead_time_hours": [1.0, 2.0, 3.0, 4.0],
                "tp_alert_count": [1, 1, 2, 3],
            }
        )
        summary = summarize_lead_times(stay_df, total_deteriorating_stays=5)
        self.assertEqual(summary["n_tp_stays"], 4)
        self.assertEqual(summary["n_deteriorating_stays"], 5)
        self.assertAlmostEqual(summary["mean_hours"], 2.5, places=4)
        self.assertAlmostEqual(summary["median_hours"], 2.5, places=4)
        self.assertAlmostEqual(summary["iqr_hours"], 1.5, places=4)
        self.assertAlmostEqual(summary["min_hours"], 1.0, places=4)
        self.assertAlmostEqual(summary["max_hours"], 4.0, places=4)

    def test_edge_case_no_positive_stays(self) -> None:
        df_neg = pd.DataFrame(
            [
                {"stay_id": 201, "hour_from_intime": 1, "instant_deterioration": 0, "target_deterioration_lead": 0},
                {"stay_id": 201, "hour_from_intime": 2, "instant_deterioration": 0, "target_deterioration_lead": 0},
            ]
        )
        stay_df, n_det = compute_stay_lead_times(df_neg, np.array([0.8, 0.9]), threshold=0.5)
        self.assertTrue(stay_df.empty)
        self.assertEqual(n_det, 0)

        summary = summarize_lead_times(stay_df, total_deteriorating_stays=n_det)
        self.assertEqual(summary["n_tp_stays"], 0)
        self.assertIsNone(summary["mean_hours"])
        self.assertIsNone(summary["median_hours"])

        model_results = {"Random Forest": {"summary": summary, "per_stay": []}}
        metadata = {
            "n_rows": 2,
            "n_patients": 1,
            "n_stays": 1,
            "n_deteriorating_stays": 0,
            "threshold": 0.5,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            png_path = render_lead_time_distribution(model_results, tmp / "empty.png", metadata=metadata)
            json_path, md_path = export_lead_time_summary(
                model_results, metadata, tmp / "empty.json", tmp / "empty.md"
            )
            self.assertTrue(png_path.is_file())
            self.assertGreater(png_path.stat().st_size, 0)
            self.assertEqual(plt.get_fignums(), [])
            self.assertTrue(json_path.is_file())
            self.assertIn("N/A", md_path.read_text(encoding="utf-8"))

    def test_png_and_summary_export(self) -> None:
        stay_df = pd.DataFrame(
            {
                "stay_id": [1, 2, 3],
                "onset_hour": [10.0, 14.0, 20.0],
                "first_alert_hour": [7.0, 10.0, 18.0],
                "lead_time_hours": [3.0, 4.0, 2.0],
                "tp_alert_count": [2, 3, 1],
            }
        )
        summary = summarize_lead_times(stay_df, total_deteriorating_stays=4)
        model_results = {
            "Logistic Regression (L2)": {"summary": summary, "per_stay": stay_df.to_dict(orient="records")},
            "Random Forest": {"summary": summary, "per_stay": stay_df.to_dict(orient="records")},
        }
        metadata = {
            "n_rows": 100,
            "n_patients": 10,
            "n_stays": 12,
            "n_deteriorating_stays": 4,
            "threshold": 0.5,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            png_path = render_lead_time_distribution(model_results, tmp / "dist.png", metadata=metadata, dpi=150)
            json_path, md_path = export_lead_time_summary(
                model_results, metadata, tmp / "summary.json", tmp / "report.md"
            )
            self.assertTrue(png_path.is_file())
            self.assertGreater(png_path.stat().st_size, 1000)
            self.assertEqual(plt.get_fignums(), [])

            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertIn("Logistic Regression (L2)", loaded["models"])
            self.assertEqual(loaded["models"]["Random Forest"]["summary"]["n_tp_stays"], 3)

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("Early Warning Lead-Time Distribution Report", md_text)
            self.assertIn("Logistic Regression (L2)", md_text)


if __name__ == "__main__":
    unittest.main()
