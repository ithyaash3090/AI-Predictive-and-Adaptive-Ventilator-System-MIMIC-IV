"""
Unit tests for longitudinal stay vital sign trajectories
(scripts/plot_stay_trajectories.py).

Verifies:
- Stay-level deterioration grouping (any target_deterioration_lead == 1 vs stable)
- Hourly trajectory statistics (0-48h, mean, std, q25, q75, iqr)
- Fallback to sf_ratio when pf_ratio is unavailable
- PNG figure creation, plt.close('all') cleanup, and zero-emoji Markdown report
- End-to-end CLI/pipeline execution returning exit code 0
"""

from __future__ import annotations

import subprocess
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

from plot_stay_trajectories import (
    GROUP_DETERIORATING,
    GROUP_STABLE,
    assign_stay_deterioration_group,
    compute_group_summary_table,
    compute_trajectory_statistics,
    generate_markdown_report,
    render_stay_trajectories,
    resolve_parameters,
    run_stay_trajectories,
)
from run_quality_checks import EMOJI_PATTERN


class TestPlotStayTrajectories(unittest.TestCase):
    """Test suite for stay deterioration grouping, trajectory stats, and plotting."""

    def setUp(self) -> None:
        # 2 Deteriorating stays (stay_id 1, 2) and 2 Stable stays (stay_id 3, 4) across hours 0..48
        rows = []
        for stay_id, is_det in [(1, True), (2, True), (3, False), (4, False)]:
            for h in range(49):
                rows.append({
                    "stay_id": stay_id,
                    "hour_from_intime": h,
                    "target_deterioration_lead": 1 if (is_det and h == 10) else 0,
                    "spo2": 91.0 + (stay_id % 2) if is_det else 98.0 - (stay_id % 2),
                    "respiratory_rate": 26.0 if is_det else 16.0,
                    "pf_ratio": 160.0 if is_det else 320.0,
                    "driving_pressure": 16.0 if is_det else 10.0,
                })
        self.synthetic_df = pd.DataFrame(rows)

    def test_assign_stay_deterioration_group(self) -> None:
        """Verifies stay-level grouping by any target_deterioration_lead == 1."""
        grouped_df, counts = assign_stay_deterioration_group(self.synthetic_df)
        self.assertEqual(counts["total_stays"], 4)
        self.assertEqual(counts["deteriorating_stays"], 2)
        self.assertEqual(counts["stable_stays"], 2)

        stay1_groups = grouped_df[grouped_df["stay_id"] == 1]["stay_group"].unique()
        stay3_groups = grouped_df[grouped_df["stay_id"] == 3]["stay_group"].unique()
        self.assertEqual(list(stay1_groups), [GROUP_DETERIORATING])
        self.assertEqual(list(stay3_groups), [GROUP_STABLE])

    def test_compute_trajectory_statistics_and_summary(self) -> None:
        """Verifies 0-48h hourly trajectory metrics and group comparison summary."""
        grouped_df, _ = assign_stay_deterioration_group(self.synthetic_df)
        params = resolve_parameters(grouped_df)
        traj_df = compute_trajectory_statistics(grouped_df, parameters=params)

        # 4 parameters * 2 groups * 49 hours (0..48) = 392 rows
        self.assertEqual(len(traj_df), 4 * 2 * 49)

        rr_det_h0 = traj_df[
            (traj_df["parameter_key"] == "respiratory_rate")
            & (traj_df["stay_group"] == GROUP_DETERIORATING)
            & (traj_df["hour"] == 0)
        ].iloc[0]
        self.assertEqual(rr_det_h0["count"], 2)
        self.assertAlmostEqual(rr_det_h0["mean"], 26.0, places=2)
        self.assertAlmostEqual(rr_det_h0["iqr"], 0.0, places=2)

        summary_df = compute_group_summary_table(grouped_df, parameters=params)
        self.assertEqual(len(summary_df), 4)
        rr_sum = summary_df[summary_df["parameter_key"] == "respiratory_rate"].iloc[0]
        self.assertAlmostEqual(rr_sum["delta_mean"], 10.0, places=2)

    def test_sf_ratio_fallback(self) -> None:
        """Verifies fallback to sf_ratio when pf_ratio is absent."""
        df_sf = self.synthetic_df.drop(columns=["pf_ratio"]).copy()
        df_sf["sf_ratio"] = 210.0
        params = resolve_parameters(df_sf, oxygenation_metric="auto")
        oxy = [p for p in params if p["key"] == "oxygenation_ratio"][0]
        self.assertEqual(oxy["column"], "sf_ratio")
        self.assertEqual(oxy["name"], "SpO2/FiO2 Ratio")

    def test_figure_creation_and_markdown_report(self) -> None:
        """Verifies clean PNG generation, plt.close('all') cleanup, and zero-emoji Markdown."""
        grouped_df, counts = assign_stay_deterioration_group(self.synthetic_df)
        params = resolve_parameters(grouped_df)
        traj_df = compute_trajectory_statistics(grouped_df, parameters=params)
        summary_df = compute_group_summary_table(grouped_df, parameters=params)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "stay_trajectories.png"
            out_md = Path(tmp_dir) / "stay_trajectories_report.md"

            res_png = render_stay_trajectories(
                traj_df, params, counts, output_path=out_png, dpi=100
            )
            self.assertEqual(res_png, out_png)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 5000)

            with open(out_png, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")

            self.assertEqual(len(plt.get_fignums()), 0)

            md_text = generate_markdown_report(summary_df, counts, output_path=out_md)
            self.assertTrue(out_md.is_file())
            self.assertEqual(EMOJI_PATTERN.findall(md_text), [])
            self.assertIn("Deteriorating vs Stable Stays", md_text)

    def test_cli_execution_end_to_end(self) -> None:
        """Verifies CLI execution on cohort CSV exits 0 and generates artifacts."""
        cohort_file = PROJECT_ROOT / "outputs" / "respiratory_cohort.csv"
        if not cohort_file.is_file():
            self.skipTest(f"Respiratory cohort CSV not found at {cohort_file}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_png = Path(tmp_dir) / "cli_trajectories.png"
            out_md = Path(tmp_dir) / "cli_trajectories.md"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "plot_stay_trajectories.py"),
                    "--cohort-path",
                    str(cohort_file),
                    "--output-png",
                    str(out_png),
                    "--output-md",
                    str(out_md),
                    "--dpi",
                    "100",
                    "--quiet",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(out_png.is_file())
            self.assertTrue(out_md.is_file())

        # Also verify direct function return code
        with tempfile.TemporaryDirectory() as tmp_dir:
            code = run_stay_trajectories(
                cohort_path=cohort_file,
                output_png=Path(tmp_dir) / "fn.png",
                output_md=Path(tmp_dir) / "fn.md",
                dpi=100,
                quiet=True,
            )
            self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
