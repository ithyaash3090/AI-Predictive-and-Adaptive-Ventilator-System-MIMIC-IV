"""
Unit tests for scripts/mock_stream.py verifying telemetry frame schema,
physiological bounds across normal/hypoxemic deterioration/recovery trajectories,
MIMIC-IV calibration fallback, determinism, and CLI --steps / --interval flags.

Assigned for Week 10 Task 10.3 (Issue #245) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.mock_stream import (
    PHYSIOLOGICAL_BOUNDS,
    VALID_TRAJECTORIES,
    generate_telemetry_stream,
    iter_telemetry_stream,
    load_mimic_baseline,
    main as mock_stream_main,
    normalize_trajectory,
    parse_args,
)


class TestMockStream(unittest.TestCase):
    """Test suite verifying mock streaming telemetry feed generator and CLI."""

    def test_frame_schema_and_rest_websocket_compatibility(self) -> None:
        """Verify frame envelope, vitals, latest_telemetry, and derived index invariants."""
        frames = generate_telemetry_stream(
            trajectory="hypoxemic_deterioration",
            steps=12,
            stay_id=31234567,
            subject_id=10123456,
            pbw_kg=70.0,
            seed=7,
            use_mimic_calibration=False,
        )
        self.assertEqual(len(frames), 12)

        required_top_keys = {
            "type",
            "source",
            "trajectory",
            "stay_id",
            "subject_id",
            "step",
            "hour_from_intime",
            "timestamp",
            "demographics",
            "vitals",
            "latest_telemetry",
        }
        required_vital_keys = {
            "spo2",
            "fio2",
            "peep",
            "plateau_pressure",
            "driving_pressure",
            "tidal_volume",
            "tidal_volume_ml",
            "vt_per_kg_pbw",
            "respiratory_rate",
            "heart_rate",
            "mean_arterial_pressure",
            "pao2",
            "paco2",
            "ph",
            "lactate",
            "sf_ratio",
            "pf_ratio",
            "rox_index",
            "predicted_risk_xgb",
        }

        for idx, frame in enumerate(frames):
            self.assertTrue(required_top_keys.issubset(frame.keys()))
            self.assertEqual(frame["type"], "telemetry_snapshot")
            self.assertEqual(frame["step"], idx)
            self.assertEqual(frame["hour_from_intime"], idx)
            self.assertEqual(frame["stay_id"], 31234567)
            self.assertEqual(frame["subject_id"], 10123456)
            self.assertEqual(frame["source"], "synthetic")
            self.assertTrue(frame["timestamp"].endswith("Z"))

            vitals = frame["vitals"]
            latest = frame["latest_telemetry"]
            self.assertTrue(required_vital_keys.issubset(vitals.keys()))
            self.assertTrue(required_vital_keys.issubset(latest.keys()))
            self.assertEqual(vitals["tidal_volume"], vitals["tidal_volume_ml"])
            self.assertAlmostEqual(
                vitals["driving_pressure"],
                round(vitals["plateau_pressure"] - vitals["peep"], 1),
                places=1,
            )
            self.assertAlmostEqual(
                vitals["sf_ratio"],
                round(vitals["spo2"] / max(0.21, vitals["fio2"]), 1),
                places=1,
            )
            self.assertAlmostEqual(
                vitals["rox_index"],
                round(vitals["sf_ratio"] / max(1.0, float(vitals["respiratory_rate"])), 2),
                places=2,
            )

    def test_all_trajectories_respect_physiological_bounds_and_trends(self) -> None:
        """Verify bounds and directional clinical trends for normal, deterioration, recovery."""
        by_trajectory = {}
        for traj in VALID_TRAJECTORIES:
            with self.subTest(trajectory=traj):
                frames = generate_telemetry_stream(
                    trajectory=traj,
                    steps=24,
                    pbw_kg=68.0,
                    seed=42,
                    use_mimic_calibration=True,
                )
                self.assertEqual(len(frames), 24)
                for frame in frames:
                    vitals = frame["vitals"]
                    for metric, (low, high) in PHYSIOLOGICAL_BOUNDS.items():
                        val = vitals[metric]
                        self.assertGreaterEqual(val, low, f"{traj} {metric}={val} < {low}")
                        self.assertLessEqual(val, high, f"{traj} {metric}={val} > {high}")
                    self.assertGreaterEqual(vitals["vt_per_kg_pbw"], 4.0)
                    self.assertLessEqual(vitals["vt_per_kg_pbw"], 8.0)
                by_trajectory[traj] = frames

        # Normal remains stable and low-risk
        normal_frames = by_trajectory["normal"]
        self.assertTrue(all(f["vitals"]["predicted_risk_xgb"] < 0.25 for f in normal_frames))
        self.assertTrue(all(f["vitals"]["spo2"] >= 93.0 for f in normal_frames))

        # Hypoxemic deterioration worsens across the stream
        det_first, det_last = by_trajectory["hypoxemic_deterioration"][0]["vitals"], by_trajectory["hypoxemic_deterioration"][-1]["vitals"]
        self.assertLess(det_last["spo2"], det_first["spo2"])
        self.assertGreater(det_last["fio2"], det_first["fio2"])
        self.assertGreater(det_last["driving_pressure"], det_first["driving_pressure"])
        self.assertGreater(det_last["predicted_risk_xgb"], det_first["predicted_risk_xgb"])

        # Recovery improves oxygenation, mechanics, and predicted risk
        rec_first, rec_last = by_trajectory["recovery"][0]["vitals"], by_trajectory["recovery"][-1]["vitals"]
        self.assertGreater(rec_last["spo2"], rec_first["spo2"])
        self.assertLess(rec_last["fio2"], rec_first["fio2"])
        self.assertLess(rec_last["driving_pressure"], rec_first["driving_pressure"])
        self.assertLess(rec_last["predicted_risk_xgb"], rec_first["predicted_risk_xgb"])

    def test_deterministic_seed_and_mimic_calibration_fallback(self) -> None:
        """Verify fixed-seed determinism and fallback to synthetic defaults when CSV missing."""
        run_a = generate_telemetry_stream(trajectory="recovery", steps=10, seed=123)
        run_b = generate_telemetry_stream(trajectory="recovery", steps=10, seed=123)
        self.assertEqual(json.dumps(run_a, sort_keys=True), json.dumps(run_b, sort_keys=True))

        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_csv = Path(tmp_dir) / "does_not_exist.csv"
            baseline, source = load_mimic_baseline(cohort_path=missing_csv)
            self.assertEqual(source, "synthetic")
            self.assertIn("spo2", baseline)

        self.assertEqual(normalize_trajectory("Hypoxemic-Deterioration"), "hypoxemic_deterioration")
        self.assertEqual(normalize_trajectory("stable"), "normal")

    def test_validation_and_cli_steps_interval_export(self) -> None:
        """Verify invalid parameter rejection and CLI --steps / --interval / --output-json."""
        with self.assertRaises(ValueError):
            generate_telemetry_stream(trajectory="unknown_mode")
        with self.assertRaises(ValueError):
            generate_telemetry_stream(steps=0)
        with self.assertRaises(ValueError):
            generate_telemetry_stream(steps=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            list(iter_telemetry_stream(steps=2, interval=-0.5))
        with self.assertRaises(ValueError):
            list(iter_telemetry_stream(steps=2, interval=float("nan")))
        with self.assertRaises(ValueError):
            generate_telemetry_stream(pbw_kg=15.0)

        args = parse_args(["--trajectory", "recovery", "--steps", "5", "--interval", "0.25"])
        self.assertEqual(args.steps, 5)
        self.assertAlmostEqual(args.interval, 0.25)

        with mock.patch("scripts.mock_stream.time.sleep") as mock_sleep:
            frames = list(iter_telemetry_stream(trajectory="normal", steps=4, interval=0.1, seed=1))
            self.assertEqual(len(frames), 4)
            self.assertEqual(mock_sleep.call_count, 3)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_json = Path(tmp_dir) / "nested" / "stream.json"
            mock_stream_main([
                "--trajectory",
                "recovery",
                "--steps",
                "6",
                "--interval",
                "0.0",
                "--output-json",
                str(out_json),
                "--quiet",
            ])
            self.assertTrue(out_json.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(payload), 6)
            self.assertEqual(payload[0]["trajectory"], "recovery")


if __name__ == "__main__":
    unittest.main()
