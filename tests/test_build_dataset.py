"""
Unit tests for end-to-end dataset build orchestrator in scripts/build_dataset.py (Task 3.4).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from build_dataset import filter_respiratory_subcohort, run_dataset_pipeline
from src.data.extractor import MimicIvExtractor


class TestBuildDatasetOrchestrator(unittest.TestCase):
    """Tests modular dataset pipeline orchestration, QC attrition, and schema checks."""

    def setUp(self):
        self.t0 = pd.Timestamp("2026-03-01 00:00:00")
        self.cohort = pd.DataFrame([
            {
                "stay_id": 1001,
                "subject_id": 501,
                "hadm_id": 601,
                "intime": self.t0,
                "outtime": self.t0 + pd.Timedelta(hours=6),
                "anchor_age": 66,
                "gender": "M",
                "pbw_kg": 70.0,
            },
            {
                "stay_id": 1002,
                "subject_id": 502,
                "hadm_id": 602,
                "intime": self.t0,
                "outtime": self.t0 + pd.Timedelta(hours=2),  # Short LOS (<4h -> excluded by QC)
                "anchor_age": 54,
                "gender": "F",
                "pbw_kg": 56.0,
            },
        ])
        self.df_diag = pd.DataFrame([
            {
                "hadm_id": 601,
                "has_respiratory_failure": 1,
                "has_ards": 0,
                "has_pneumonia": 0,
                "has_copd": 0,
                "has_sepsis": 0,
            },
            {
                "hadm_id": 602,
                "has_respiratory_failure": 0,
                "has_ards": 0,
                "has_pneumonia": 0,
                "has_copd": 0,
                "has_sepsis": 0,
            },
        ])

        chart_rows = []
        for h in range(6):
            ts = self.t0 + pd.Timedelta(hours=h)
            chart_rows.extend([
                {"stay_id": 1001, "charttime": ts, "item_name": "heart_rate", "valuenum": 84.0},
                {"stay_id": 1001, "charttime": ts, "item_name": "respiratory_rate", "valuenum": 20.0},
                {"stay_id": 1001, "charttime": ts, "item_name": "spo2", "valuenum": 94.0 if h < 4 else 86.0},
                {"stay_id": 1001, "charttime": ts, "item_name": "fio2", "valuenum": 0.45 if h < 4 else 0.75},
                {"stay_id": 1001, "charttime": ts, "item_name": "peep_set", "valuenum": 8.0},
                {"stay_id": 1001, "charttime": ts, "item_name": "tidal_volume_set", "valuenum": 420.0},
                {"stay_id": 1001, "charttime": ts, "item_name": "plateau_pressure", "valuenum": 22.0},
            ])
        self.df_chart = pd.DataFrame(chart_rows)
        self.df_lab = pd.DataFrame([
            {"subject_id": 501, "hadm_id": 601, "charttime": self.t0, "item_name": "ph", "valuenum": 7.36},
            {"subject_id": 501, "hadm_id": 601, "charttime": self.t0, "item_name": "paco2", "valuenum": 44.0},
            {"subject_id": 501, "hadm_id": 601, "charttime": self.t0, "item_name": "pao2", "valuenum": 88.0},
        ])

    def _build_mocked_extractor(self) -> MimicIvExtractor:
        ext = MimicIvExtractor()
        ext.load_cohort = MagicMock(return_value=self.cohort)
        ext.load_comorbidities = MagicMock(return_value=self.df_diag)
        ext.extract_chartevents = MagicMock(return_value=self.df_chart)
        ext.extract_labevents = MagicMock(return_value=self.df_lab)
        return ext

    def test_run_dataset_pipeline_end_to_end_with_exports(self):
        """Verifies full orchestration flow, QC attrition, labeling, schema validation, and CSV export."""
        ext = self._build_mocked_extractor()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = Path(tmpdir) / "processed.csv"
            resp_csv = Path(tmpdir) / "resp.csv"

            df_labeled, summary = run_dataset_pipeline(
                output_path=out_csv,
                respiratory_output_path=resp_csv,
                extractor=ext,
            )

            self.assertTrue(out_csv.is_file())
            self.assertTrue(resp_csv.is_file())
            self.assertTrue(summary["schema_validation"]["valid"])
            self.assertEqual(summary["attrition"]["initial_stays"], 2)
            self.assertEqual(summary["attrition"]["excluded_short_los_stays"], 1)
            self.assertEqual(summary["attrition"]["final_stays"], 1)
            self.assertGreater(summary["label_audit"]["positive_count"], 0)
            self.assertEqual(df_labeled["stay_id"].unique().tolist(), [1001])

    def test_filter_respiratory_subcohort(self):
        """Verifies respiratory diagnosis flag filtering and empty handling."""
        df = pd.DataFrame([
            {"stay_id": 1, "has_respiratory_failure": 1, "has_ards": 0, "has_pneumonia": 0, "has_copd": 0},
            {"stay_id": 2, "has_respiratory_failure": 0, "has_ards": 0, "has_pneumonia": 0, "has_copd": 0},
            {"stay_id": 3, "has_respiratory_failure": 0, "has_ards": 1, "has_pneumonia": 0, "has_copd": 0},
        ])
        sub = filter_respiratory_subcohort(df)
        self.assertEqual(sub["stay_id"].tolist(), [1, 3])
        self.assertTrue((sub["is_respiratory_cohort"] == 1).all())

    def test_pipeline_aborts_when_all_stays_excluded_by_qc(self):
        """Verifies ValueError is raised when strict QC rules leave zero valid stays."""
        ext = self._build_mocked_extractor()
        with self.assertRaises(ValueError):
            run_dataset_pipeline(output_path=None, min_age=99, extractor=ext)


if __name__ == "__main__":
    unittest.main()
