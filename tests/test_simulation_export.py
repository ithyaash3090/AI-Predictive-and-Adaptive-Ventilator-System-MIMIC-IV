"""
Unit tests for structured JSON and CSV simulation telemetry export utilities
and schema validation in scripts/run_simulation.py.

Assigned for Week 9 Task 9.7 (Issue #227) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_simulation import (
    CSV_TELEMETRY_COLUMNS,
    export_simulation_telemetry,
    main as run_simulation_main,
    run_closed_loop_benchmark,
    validate_exported_csv,
    validate_exported_json,
    validate_simulation_results,
)


class TestSimulationExport(unittest.TestCase):
    """Test suite verifying JSON/CSV simulation telemetry exports and schemas."""

    def test_export_json_and_csv_creates_nested_dirs_and_validates_schema(self):
        """Verify missing parent directories are created and exported schemas round-trip."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            json_path = tmp_root / "nested" / "json" / "simulation_results.json"
            csv_path = tmp_root / "nested" / "csv" / "telemetry.csv"

            results = run_closed_loop_benchmark(
                scenario="acute_lung_injury",
                total_steps=24,
                output_json=json_path,
                output_csv=csv_path,
                quiet=True,
            )

            self.assertTrue(json_path.is_file())
            self.assertTrue(csv_path.is_file())

            loaded_json = validate_exported_json(json_path)
            self.assertEqual(loaded_json["total_steps"], 24)
            self.assertEqual(len(loaded_json["fixed_history"]), 24)
            self.assertEqual(len(loaded_json["adaptive_history"]), 24)
            self.assertEqual(
                loaded_json["summary"]["adaptive_strategy"]["min_spo2"],
                results["summary"]["adaptive_strategy"]["min_spo2"],
            )

            csv_rows = validate_exported_csv(csv_path)
            self.assertEqual(len(csv_rows), 48)
            fixed_rows = [r for r in csv_rows if r["strategy"] == "fixed"]
            adaptive_rows = [r for r in csv_rows if r["strategy"] == "adaptive"]
            self.assertEqual(len(fixed_rows), 24)
            self.assertEqual(len(adaptive_rows), 24)

            # Summary metrics and trajectory ordering match JSON output
            self.assertEqual(
                [int(r["step"]) for r in fixed_rows],
                list(range(24)),
            )
            self.assertAlmostEqual(
                float(adaptive_rows[0]["strategy_min_spo2"]),
                loaded_json["summary"]["adaptive_strategy"]["min_spo2"],
                places=2,
            )

    def test_cli_flags_output_json_and_output_csv(self):
        """Verify CLI entrypoint supports --output-json, --output-csv, and --total-steps."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            json_path = tmp_root / "cli_out" / "bench.json"
            csv_path = tmp_root / "cli_out" / "bench.csv"

            run_simulation_main(
                [
                    "--scenario",
                    "copd_exacerbation",
                    "--total-steps",
                    "12",
                    "--output-json",
                    str(json_path),
                    "--output-csv",
                    str(csv_path),
                    "--quiet",
                ]
            )

            loaded_json = validate_exported_json(json_path)
            self.assertEqual(loaded_json["scenario"], "copd_exacerbation")
            self.assertEqual(loaded_json["total_steps"], 12)

            csv_rows = validate_exported_csv(csv_path)
            self.assertEqual(len(csv_rows), 24)

    def test_validation_rejects_corrupted_payloads_and_invalid_exports(self):
        """Verify schema validation catches missing keys, NaNs, and truncated files."""
        valid = run_closed_loop_benchmark(
            scenario="acute_lung_injury",
            total_steps=6,
            output_json=None,
            output_csv=None,
            quiet=True,
        )

        # Missing top-level or summary keys
        missing_summary = copy.deepcopy(valid)
        del missing_summary["summary"]
        with self.assertRaises(ValueError):
            validate_simulation_results(missing_summary)

        # NaN in vital sign telemetry
        nan_payload = copy.deepcopy(valid)
        nan_payload["fixed_history"][0]["vitals"]["spo2"] = float("nan")
        with self.assertRaises(ValueError):
            validate_simulation_results(nan_payload)

        # Mismatched total_steps vs history length
        bad_steps = copy.deepcopy(valid)
        bad_steps["total_steps"] = 10
        with self.assertRaises(ValueError):
            validate_simulation_results(bad_steps)

        # At least one export target required
        with self.assertRaises(ValueError):
            export_simulation_telemetry(valid, output_json=None, output_csv=None)

        # Corrupted CSV headers / missing file
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            bad_csv = tmp_root / "bad_header.csv"
            with bad_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["step", "spo2"])
                writer.writerow([0, 95.0])
            with self.assertRaises(ValueError):
                validate_exported_csv(bad_csv)

            # Imbalanced strategy counts inside CSV with full headers
            imbalanced_csv = tmp_root / "imbalanced.csv"
            valid_csv = tmp_root / "valid.csv"
            export_simulation_telemetry(valid, output_csv=valid_csv)
            with valid_csv.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            fixed_only = [r for r in rows if r["strategy"] == "fixed"]
            with imbalanced_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(CSV_TELEMETRY_COLUMNS))
                writer.writeheader()
                writer.writerows(fixed_only)
            with self.assertRaises(ValueError):
                validate_exported_csv(imbalanced_csv)

            # Missing JSON file
            with self.assertRaises(ValueError):
                validate_exported_json(tmp_root / "missing.json")

            # Corrupted JSON missing key on disk
            bad_json = tmp_root / "bad.json"
            bad_json.write_text(json.dumps({"scenario": "test"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_exported_json(bad_json)


if __name__ == "__main__":
    unittest.main()
