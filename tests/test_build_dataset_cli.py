"""
Unit tests for CLI argument parser in scripts/build_dataset.py (Week 3 Task 3.11).
Verifies default arguments, custom argument parsing, flag overrides, --help output,
and clean wiring of parsed arguments into run_dataset_pipeline(...) inside main().
"""

from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_dataset import DEFAULT_BASE_DIR, DEFAULT_OUTPUT_PATH, main, parse_args


class TestBuildDatasetCLI(unittest.TestCase):
    """Test suite for scripts/build_dataset.py CLI argument parser."""

    def test_parse_args_defaults(self):
        """Verify all default CLI argument values match specification."""
        args = parse_args([])
        self.assertEqual(args.base_dir, str(DEFAULT_BASE_DIR))
        self.assertEqual(args.output_path, str(DEFAULT_OUTPUT_PATH))
        self.assertIsNone(args.respiratory_output)
        self.assertEqual(args.lookahead_hours, 4)
        self.assertEqual(args.min_age, 18)
        self.assertAlmostEqual(args.min_los_hours, 4.0)
        self.assertEqual(args.min_hourly_intervals, 3)
        self.assertEqual(args.ffill_limit, 6)
        self.assertEqual(args.bfill_limit, 0)
        self.assertFalse(args.strict_bounds)

    def test_parse_args_custom_overrides(self):
        """Verify custom values and boolean flags override defaults cleanly."""
        args = parse_args([
            "--base-dir", "/tmp/custom_mimic",
            "--output-path", "/tmp/out.csv",
            "--respiratory-output", "/tmp/resp.csv",
            "--lookahead-hours", "6",
            "--min-age", "21",
            "--min-los-hours", "8.5",
            "--min-hourly-intervals", "5",
            "--ffill-limit", "12",
            "--bfill-limit", "2",
            "--strict-bounds",
        ])
        self.assertEqual(args.base_dir, "/tmp/custom_mimic")
        self.assertEqual(args.output_path, "/tmp/out.csv")
        self.assertEqual(args.respiratory_output, "/tmp/resp.csv")
        self.assertEqual(args.lookahead_hours, 6)
        self.assertEqual(args.min_age, 21)
        self.assertAlmostEqual(args.min_los_hours, 8.5)
        self.assertEqual(args.min_hourly_intervals, 5)
        self.assertEqual(args.ffill_limit, 12)
        self.assertEqual(args.bfill_limit, 2)
        self.assertTrue(args.strict_bounds)

    def test_help_output_contains_all_flags(self):
        """Verify --help prints usage and all 10 supported CLI flags."""
        buf = io.StringIO()
        with redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                parse_args(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = buf.getvalue()
        expected_flags = [
            "--base-dir",
            "--output-path",
            "--respiratory-output",
            "--lookahead-hours",
            "--min-age",
            "--min-los-hours",
            "--min-hourly-intervals",
            "--ffill-limit",
            "--bfill-limit",
            "--strict-bounds",
        ]
        for flag in expected_flags:
            self.assertIn(flag, help_text)

    def test_main_wires_parsed_args_into_run_dataset_pipeline(self):
        """Verify main() passes parsed CLI arguments directly to run_dataset_pipeline."""
        mock_summary = {
            "rows": 100,
            "columns": 41,
            "respiratory_rows": 50,
            "respiratory_stays": 5,
            "attrition": {"initial_stays": 10, "final_stays": 8, "final_patients": 7},
            "label_audit": {"positive_prevalence": 0.15, "positive_count": 15, "total_rows": 100},
            "schema_validation": {"valid": True, "warnings_count": 0, "outlier_counts": {}},
            "saved_paths": {
                "processed_cohort": "/tmp/out.csv",
                "respiratory_cohort": "/tmp/resp.csv",
            },
        }
        with patch("build_dataset.run_dataset_pipeline", return_value=(pd.DataFrame(), mock_summary)) as mock_run:
            buf = io.StringIO()
            with redirect_stdout(buf):
                ret = main([
                    "--base-dir", "/tmp/mimic",
                    "--output-path", "/tmp/out.csv",
                    "--respiratory-output", "/tmp/resp.csv",
                    "--lookahead-hours", "6",
                    "--min-age", "21",
                    "--min-los-hours", "6.0",
                    "--min-hourly-intervals", "4",
                    "--ffill-limit", "8",
                    "--bfill-limit", "1",
                    "--strict-bounds",
                ])

        self.assertEqual(ret, 0)
        mock_run.assert_called_once_with(
            base_dir="/tmp/mimic",
            output_path="/tmp/out.csv",
            respiratory_output_path="/tmp/resp.csv",
            lookahead_hours=6,
            min_age=21,
            min_los_hours=6.0,
            min_hourly_intervals=4,
            ffill_limit=8,
            bfill_limit=1,
            strict_bounds=True,
        )
        self.assertIn("Respiratory CSV", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
