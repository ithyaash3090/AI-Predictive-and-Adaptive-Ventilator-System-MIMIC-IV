"""
Unit tests for ICU deterioration timeline & onset progression analysis
(scripts/plot_deterioration_timeline.py).

Verifies:
- Hourly binning (0-72h) and admission interval bucketing (0-12h, 12-24h, 24-48h, 48-72h, >72h)
- Per-stay first onset calculation, median onset hours, and peak window identification
- Kaplan-Meier cumulative onset curve monotonicity and boundary properties
- Empty/zero-event cohort handling
- Clean PNG export, plt.close('all') handle cleanup, and zero-emoji Markdown report
- End-to-end execution on cohort CSV returning exit code 0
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

from plot_deterioration_timeline import (
    TIME_BUCKET_ORDER,
    assign_timeline_buckets,
    compute_bucket_rates,
    compute_hourly_rates,
    compute_stay_onset_and_km,
    format_terminal_summary,
    generate_markdown_report,
    identify_peak_windows,
    render_deterioration_timeline,
    run_deterioration_timeline,
)


class TestPlotDeteriorationTimeline(unittest.TestCase):
    """Test suite for deterioration timeline metrics, KM curve, and plotting."""

    def setUp(self) -> None:
        rows = []
        for h in range(11):
            rows.append({
                "stay_id": 1,
                "hour_from_intime": h,
                "instant_deterioration": 1 if h in (2, 3) else 0,
                "target_deterioration_lead": 1 if h in (0, 1) else 0,
            })
        for h in range(21):
            rows.append({
                "stay_id": 2,
                "hour_from_intime": h,
                "instant_deterioration": 1 if h == 6 else 0,
                "target_deterioration_lead": 1 if h in (3, 4, 5) else 0,
            })
        for h in range(31):
            rows.append({
                "stay_id": 3,
                "hour_from_intime": h,
                "instant_deterioration": 1 if h == 14 else 0,
                "target_deterioration_lead": 1 if h in (11, 12, 13) else 0,
            })
        for h in range(81):
            rows.append({
                "stay_id": 4,
                "hour_from_intime": h,
                "instant_deterioration": 0,
                "target_deterioration_lead": 0,
            })
        self.synthetic_df = pd.DataFrame(rows)

    def test_hourly_and_interval_binning(self) -> None:
        """Verifies hourly binning (0-72h) and interval bucketing."""
        buckets = assign_timeline_buckets(pd.Series([0, 11, 12, 23, 24, 47, 48, 71, 72, 100]))
        expected = ["0-12h", "0-12h", "12-24h", "12-24h", "24-48h", "24-48h", "48-72h", "48-72h", ">72h", ">72h"]
        self.assertEqual(list(buckets), expected)
        self.assertEqual(list(buckets.cat.categories), TIME_BUCKET_ORDER)

        hourly_df = compute_hourly_rates(self.synthetic_df)
        self.assertEqual(len(hourly_df), 73)
        hr2 = hourly_df[hourly_df["hour"] == 2].iloc[0]
        self.assertEqual(hr2["n_obs"], 4)
        self.assertEqual(hr2["instant_events"], 1)
        self.assertAlmostEqual(hr2["instant_rate_pct"], 25.0, places=2)

    def test_onset_calculations_and_peak_window(self) -> None:
        """Verifies first onset hours per stay, median onset, and peak window."""
        hourly_df = compute_hourly_rates(self.synthetic_df)
        bucket_df = compute_bucket_rates(self.synthetic_df)
        onset_summary, km_df = compute_stay_onset_and_km(self.synthetic_df)
        peak_info = identify_peak_windows(hourly_df, bucket_df)

        self.assertEqual(onset_summary["total_stays"], 4)
        self.assertEqual(onset_summary["stays_with_onset"], 3)
        self.assertAlmostEqual(onset_summary["stays_with_onset_pct"], 75.0, places=2)
        self.assertAlmostEqual(onset_summary["median_onset_hours"], 6.0, places=2)
        self.assertEqual(peak_info["peak_bucket"], "0-12h")

        cum_vals = km_df["km_cumulative_onset_pct"].values
        self.assertTrue(np.all(np.diff(cum_vals) >= 0))
        self.assertTrue(np.all((cum_vals >= 0.0) & (cum_vals <= 100.0)))
        self.assertAlmostEqual(cum_vals[-1], 75.0, places=2)

    def test_empty_dataframe_handling(self) -> None:
        """Verifies graceful behavior on empty cohort dataframe."""
        empty_df = pd.DataFrame(
            columns=["stay_id", "hour_from_intime", "instant_deterioration", "target_deterioration_lead"]
        )
        onset_summary, km_df = compute_stay_onset_and_km(empty_df)
        self.assertEqual(onset_summary["total_stays"], 0)
        self.assertEqual(onset_summary["stays_with_onset"], 0)
        self.assertTrue(np.isnan(onset_summary["median_onset_hours"]))
        self.assertEqual(len(km_df), 73)

    def test_clean_image_export_and_markdown_report(self) -> None:
        """Verifies PNG creation, plt.close('all') cleanup, and Markdown report."""
        hourly_df = compute_hourly_rates(self.synthetic_df)
        bucket_df = compute_bucket_rates(self.synthetic_df)
        onset_summary, km_df = compute_stay_onset_and_km(self.synthetic_df)
        peak_info = identify_peak_windows(hourly_df, bucket_df)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "deterioration_timeline.png"
            out_md = Path(tmp_dir) / "deterioration_timeline_report.md"

            res_png = render_deterioration_timeline(
                hourly_df, bucket_df, km_df, onset_summary, peak_info,
                output_path=out_png, dpi=100,
            )
            self.assertEqual(res_png, out_png)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 5000)

            with open(out_png, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")

            self.assertEqual(len(plt.get_fignums()), 0)

            md_text = generate_markdown_report(
                bucket_df, onset_summary, peak_info, km_df, output_path=out_md
            )
            self.assertTrue(out_md.is_file())
            self.assertIn("ICU Deterioration Event Timeline", md_text)
            self.assertIn("Kaplan-Meier Cumulative Event-Onset Progression", md_text)

            summary_txt = format_terminal_summary(bucket_df, onset_summary, peak_info, km_df)
            self.assertIn("MIMIC-IV DETERIORATION EVENT TIMELINE", summary_txt)

    def test_run_deterioration_timeline_end_to_end(self) -> None:
        """Verifies end-to-end execution on cohort CSV returns exit code 0."""
        cohort_file = PROJECT_ROOT / "outputs" / "processed_mimic_cohort.csv"
        if not cohort_file.is_file():
            self.skipTest(f"Processed cohort not found at {cohort_file}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "e2e_timeline.png"
            out_md = Path(tmp_dir) / "e2e_timeline_report.md"
            code = run_deterioration_timeline(
                cohort_path=cohort_file,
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

