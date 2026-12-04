"""
Unit tests for Driving Pressure validation and ARDSNet strain audit.
Verifies scripts/validate_driving_pressure.py functions:
- validate_driving_pressure_dataframe (arithmetic consistency, clipping bounds [0, 40])
- ARDSNet strain stratification counts (Protective, Elevated Risk, Severe Barotrauma Risk)
- paradoxical negative-delta detection (Pplat < PEEP) & missing Pplat count
- generate_markdown_report & run_driving_pressure_validation end-to-end
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root and scripts directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from validate_driving_pressure import (
    generate_markdown_report,
    run_driving_pressure_validation,
    validate_driving_pressure_dataframe,
)


class TestValidateDrivingPressure(unittest.TestCase):
    """Test suite for driving pressure arithmetic, strain stratification, and reporting."""

    def test_arithmetic_consistency_and_strain_stratification(self):
        """Verify exact Delta P = Pplat - PEEP arithmetic and ARDSNet strain buckets."""
        df = pd.DataFrame([
            # Protective (<= 14.0): 18 - 8 = 10.0
            {"plateau_pressure": 18.0, "peep": 8.0, "driving_pressure": 10.0},
            # Protective boundary (== 14.0): 24 - 10 = 14.0
            {"plateau_pressure": 24.0, "peep": 10.0, "driving_pressure": 14.0},
            # Elevated Risk (14.0 < DP <= 18.0): 26 - 10 = 16.0
            {"plateau_pressure": 26.0, "peep": 10.0, "driving_pressure": 16.0},
            # Severe Barotrauma Risk (> 18.0): 32 - 10 = 22.0
            {"plateau_pressure": 32.0, "peep": 10.0, "driving_pressure": 22.0},
            # Missing Pplat when PEEP is present
            {"plateau_pressure": np.nan, "peep": 8.0, "driving_pressure": np.nan},
        ])

        res = validate_driving_pressure_dataframe(df, cohort_name="synthetic.csv")
        self.assertTrue(res["passed"])
        self.assertEqual(res["both_pplat_peep_present"], 4)
        self.assertEqual(res["arithmetic_mismatches"], 0)
        self.assertEqual(res["out_of_clip_bounds"], 0)
        self.assertEqual(res["missing_pplat_when_peep_present"], 1)
        self.assertEqual(res["protective_count"], 2)
        self.assertEqual(res["elevated_count"], 1)
        self.assertEqual(res["severe_count"], 1)

    def test_negative_delta_and_mismatch_detection(self):
        """Verify paradoxical negative delta (Pplat < PEEP) and arithmetic mismatch detection."""
        df = pd.DataFrame([
            # Paradoxical negative delta clipped to 0.0
            {"plateau_pressure": 8.0, "peep": 12.0, "driving_pressure": 0.0},
            # Arithmetic mismatch: 25 - 10 = 15.0, but stored 12.0
            {"plateau_pressure": 25.0, "peep": 10.0, "driving_pressure": 12.0},
        ])

        res = validate_driving_pressure_dataframe(df, cohort_name="mismatch.csv")
        self.assertEqual(res["paradoxical_negative_deltas"], 1)
        self.assertEqual(res["arithmetic_mismatches"], 1)
        self.assertFalse(res["passed"])

    def test_markdown_report_and_end_to_end_pipeline(self):
        """Verify Markdown report persistence and end-to-end execution on real cohort CSVs."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_md = Path(tmp_dir) / "driving_pressure_validation.md"
            ret = run_driving_pressure_validation(output_md=str(out_md))
            self.assertEqual(ret, 0)
            self.assertTrue(out_md.is_file())
            content = out_md.read_text(encoding="utf-8")
            self.assertIn("# MIMIC-IV Driving Pressure Validation & ARDSNet Strain Audit Report", content)
            self.assertIn("processed_mimic_cohort.csv", content)
            self.assertIn("Protective", content)
            self.assertIn("Severe Barotrauma Risk", content)


if __name__ == "__main__":
    unittest.main()
