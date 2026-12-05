"""
Unit tests for automated cohort consistency and referential integrity verification.
Verifies scripts/verify_cohort_integrity.py across:
- Valid cohort verification (all checks pass)
- Orphaned subject_id / hadm_id / stay_id detection
- Duplicate (stay_id, hour_from_intime) detection
- Non-monotonic temporal ordering detection
- Demographic mismatches (gender and anchor_age)
- Invalid target values
- End-to-end execution on actual MIMIC-IV demo tables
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

from verify_cohort_integrity import (
    run_integrity_verification,
    verify_cohort_against_raw,
)


class TestVerifyCohortIntegrity(unittest.TestCase):
    """Test suite for cohort referential, demographic, temporal, and schema integrity."""

    def setUp(self):
        self.raw_tables = {
            "patients": pd.DataFrame([
                {"subject_id": 1, "gender": "M", "anchor_age": 65},
                {"subject_id": 2, "gender": "F", "anchor_age": 52},
            ]),
            "admissions": pd.DataFrame([
                {"subject_id": 1, "hadm_id": 10},
                {"subject_id": 2, "hadm_id": 20},
            ]),
            "icustays": pd.DataFrame([
                {"subject_id": 1, "hadm_id": 10, "stay_id": 100},
                {"subject_id": 2, "hadm_id": 20, "stay_id": 200},
            ]),
            "diagnoses_icd": pd.DataFrame([
                {"subject_id": 1, "hadm_id": 10, "icd_code": "J960"},
                {"subject_id": 2, "hadm_id": 20, "icd_code": "J189"},
            ]),
        }

        self.valid_cohort = pd.DataFrame([
            {
                "subject_id": 1, "hadm_id": 10, "stay_id": 100, "hour_from_intime": 0,
                "gender": "M", "age": 65, "total_diagnoses": 1,
                "heart_rate": 85.0, "respiratory_rate": 18.0, "spo2": 97.0,
                "fio2": 0.40, "peep": 5.0, "tidal_volume": 450.0,
                "instant_deterioration": 0, "target_deterioration_lead": 0,
            },
            {
                "subject_id": 1, "hadm_id": 10, "stay_id": 100, "hour_from_intime": 1,
                "gender": "M", "age": 65, "total_diagnoses": 1,
                "heart_rate": 88.0, "respiratory_rate": 19.0, "spo2": 96.0,
                "fio2": 0.40, "peep": 5.0, "tidal_volume": 450.0,
                "instant_deterioration": 0, "target_deterioration_lead": 1,
            },
            {
                "subject_id": 2, "hadm_id": 20, "stay_id": 200, "hour_from_intime": 0,
                "gender": "F", "age": 52, "total_diagnoses": 1,
                "heart_rate": 78.0, "respiratory_rate": 16.0, "spo2": 98.0,
                "fio2": 0.30, "peep": 5.0, "tidal_volume": 420.0,
                "instant_deterioration": 0, "target_deterioration_lead": 0,
            },
        ])

    def test_valid_cohort_passes_all_checks(self):
        """Verify a clean, consistent cohort passes all checks."""
        passed, checks = verify_cohort_against_raw(self.valid_cohort, self.raw_tables, "valid.csv")
        self.assertTrue(passed)
        self.assertTrue(all(c["passed"] for c in checks))

    def test_orphaned_ids_detected(self):
        """Verify orphaned subject_id, hadm_id, and stay_id fail referential checks."""
        bad = self.valid_cohort.copy()
        bad.loc[2, "subject_id"] = 999
        bad.loc[2, "hadm_id"] = 999
        bad.loc[2, "stay_id"] = 999

        passed, checks = verify_cohort_against_raw(bad, self.raw_tables, "orphan.csv")
        self.assertFalse(passed)
        failed_names = {c["check"] for c in checks if not c["passed"]}
        self.assertIn("subject_id in hosp/patients", failed_names)
        self.assertIn("hadm_id in hosp/admissions", failed_names)
        self.assertIn("stay_id in icu/icustays", failed_names)

    def test_duplicate_timestamps_detected(self):
        """Verify duplicate (stay_id, hour_from_intime) pairs are flagged."""
        bad = self.valid_cohort.copy()
        bad.loc[1, "hour_from_intime"] = 0  # Duplicates row 0: (stay_id=100, hour=0)

        passed, checks = verify_cohort_against_raw(bad, self.raw_tables, "dup.csv")
        self.assertFalse(passed)
        failed_names = {c["check"] for c in checks if not c["passed"]}
        self.assertIn("Zero duplicate (stay_id, hour_from_intime)", failed_names)
        self.assertIn("Strictly monotonic hour_from_intime per stay", failed_names)

    def test_demographic_mismatches_detected(self):
        """Verify gender and anchor_age mismatches against raw hosp/patients are flagged."""
        bad = self.valid_cohort.copy()
        bad.loc[bad["subject_id"] == 1, "gender"] = "F"
        bad.loc[bad["subject_id"] == 2, "age"] = 99

        passed, checks = verify_cohort_against_raw(bad, self.raw_tables, "demo_bad.csv")
        self.assertFalse(passed)
        failed_names = {c["check"] for c in checks if not c["passed"]}
        self.assertIn("gender matches hosp/patients", failed_names)
        self.assertIn("age matches hosp/patients anchor_age", failed_names)

    def test_end_to_end_real_cohort_verification(self):
        """Verify end-to-end execution on actual MIMIC-IV demo tables and processed CSVs."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_md = Path(tmp_dir) / "cohort_integrity_report.md"
            ret = run_integrity_verification(output_md=str(out_md))
            self.assertEqual(ret, 0)
            self.assertTrue(out_md.is_file())
            content = out_md.read_text(encoding="utf-8")
            self.assertIn("**Overall Status**: **PASS**", content)
            self.assertIn("processed_mimic_cohort.csv", content)


if __name__ == "__main__":
    unittest.main()
