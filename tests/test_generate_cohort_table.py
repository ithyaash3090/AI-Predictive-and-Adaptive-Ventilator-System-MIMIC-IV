"""
Unit tests for publication-grade Markdown cohort summary table generator.
Verifies scripts/generate_cohort_table.py functions:
- stratify_cohort (Overall vs Deterioration Event Stays vs Stable Stays)
- format_median_iqr & format_mean_sd
- compute_stratum_metrics
- build_markdown_table & Markdown file export
- run_cohort_table_pipeline end-to-end execution
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd

# Add project root and scripts directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generate_cohort_table import (
    build_markdown_table,
    compute_stratum_metrics,
    format_mean_sd,
    format_median_iqr,
    run_cohort_table_pipeline,
    stratify_cohort,
)


class TestGenerateCohortTable(unittest.TestCase):
    """Test suite for cohort stratification, IQR formatting, and Markdown export."""

    def setUp(self):
        self.synthetic_df = pd.DataFrame([
            # Stay 101 (Patient 1): Deterioration stay (2 rows)
            {
                "subject_id": 1, "stay_id": 101, "age": 70.0, "gender": "M", "pbw_kg": 70.0,
                "heart_rate": 100.0, "respiratory_rate": 24.0, "spo2": 93.0,
                "mean_arterial_pressure": 70.0, "fio2": 0.60, "peep": 10.0,
                "driving_pressure": 14.0, "sf_ratio": 155.0, "rox_index": 6.5,
                "has_respiratory_failure": 1, "has_ards": 1, "has_pneumonia": 0,
                "has_copd": 0, "has_sepsis": 1, "instant_deterioration": 0,
            },
            {
                "subject_id": 1, "stay_id": 101, "age": 70.0, "gender": "M", "pbw_kg": 70.0,
                "heart_rate": 110.0, "respiratory_rate": 28.0, "spo2": 89.0,
                "mean_arterial_pressure": 65.0, "fio2": 0.70, "peep": 12.0,
                "driving_pressure": 16.0, "sf_ratio": 127.1, "rox_index": 4.5,
                "has_respiratory_failure": 1, "has_ards": 1, "has_pneumonia": 0,
                "has_copd": 0, "has_sepsis": 1, "instant_deterioration": 1,
            },
            # Stay 102 (Patient 2): Stable stay (2 rows)
            {
                "subject_id": 2, "stay_id": 102, "age": 50.0, "gender": "F", "pbw_kg": 56.0,
                "heart_rate": 76.0, "respiratory_rate": 16.0, "spo2": 98.0,
                "mean_arterial_pressure": 82.0, "fio2": 0.30, "peep": 5.0,
                "driving_pressure": 10.0, "sf_ratio": 326.7, "rox_index": 20.4,
                "has_respiratory_failure": 0, "has_ards": 0, "has_pneumonia": 1,
                "has_copd": 0, "has_sepsis": 0, "instant_deterioration": 0,
            },
            {
                "subject_id": 2, "stay_id": 102, "age": 50.0, "gender": "F", "pbw_kg": 56.0,
                "heart_rate": 78.0, "respiratory_rate": 16.0, "spo2": 98.0,
                "mean_arterial_pressure": 84.0, "fio2": 0.30, "peep": 5.0,
                "driving_pressure": 10.0, "sf_ratio": 326.7, "rox_index": 20.4,
                "has_respiratory_failure": 0, "has_ards": 0, "has_pneumonia": 1,
                "has_copd": 0, "has_sepsis": 0, "instant_deterioration": 0,
            },
        ])

    def test_iqr_and_mean_sd_formatting(self):
        """Verify median [IQR] and mean +/- SD formatting on known values."""
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertEqual(format_median_iqr(s, decimals=1), "30.0 [20.0 - 40.0]")
        self.assertEqual(format_mean_sd(s, decimals=1), "30.0 +/- 15.8")
        self.assertEqual(format_median_iqr(pd.Series([float("nan")])), "N/A")

    def test_stratify_cohort_counts(self):
        """Verify Overall vs Deterioration Event Stays vs Stable Stays stratification."""
        df_all, df_det, df_stable = stratify_cohort(self.synthetic_df)
        self.assertEqual(df_all["stay_id"].nunique(), 2)
        self.assertEqual(df_det["stay_id"].nunique(), 1)
        self.assertEqual(df_stable["stay_id"].nunique(), 1)
        self.assertEqual(len(df_all), 4)
        self.assertEqual(len(df_det), 2)
        self.assertEqual(len(df_stable), 2)
        self.assertEqual(int(df_det["stay_id"].iloc[0]), 101)
        self.assertEqual(int(df_stable["stay_id"].iloc[0]), 102)

    def test_compute_stratum_metrics_and_markdown_export(self):
        """Verify stratum metrics computation and GitHub-Flavored Markdown generation."""
        df_all, df_det, df_stable = stratify_cohort(self.synthetic_df)
        m_all = compute_stratum_metrics(df_all)
        m_det = compute_stratum_metrics(df_det)
        m_stable = compute_stratum_metrics(df_stable)

        self.assertEqual(m_all["n_patients"], 2)
        self.assertEqual(m_all["n_stays"], 2)
        self.assertEqual(m_all["gender"], "50.0% F / 50.0% M")
        self.assertEqual(m_det["comorbidities"]["ARDS"], "100.0% (1)")
        self.assertEqual(m_stable["comorbidities"]["ARDS"], "0.0% (0)")

        md = build_markdown_table(m_all, m_det, m_stable, Path("outputs/synthetic.csv"))
        self.assertIn("| Characteristic | Overall Cohort | Deterioration Event Stays | Stable Stays |", md)
        self.assertIn("| Unique Patients (n) | 2 | 1 | 1 |", md)
        self.assertIn("| Acute Respiratory Failure |", md)

    def test_run_cohort_table_pipeline_end_to_end(self):
        """Verify end-to-end execution on processed cohort CSV and Markdown file export."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_md = Path(tmp_dir) / "cohort_summary_table.md"
            ret = run_cohort_table_pipeline(
                cohort_path="outputs/processed_mimic_cohort.csv",
                output_md=str(out_md),
            )
            self.assertEqual(ret, 0)
            self.assertTrue(out_md.is_file())
            content = out_md.read_text(encoding="utf-8")
            self.assertIn("# MIMIC-IV Cohort Summary Table (Table 1)", content)
            self.assertIn("| Total ICU Stays (n) | 139 | 63 | 76 |", content)


if __name__ == "__main__":
    unittest.main()
