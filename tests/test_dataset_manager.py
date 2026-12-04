"""
Unit tests for reproducible cohort caching and dataset versioning manager (Task 3.8).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_manager import DatasetVersionManager


class TestDatasetVersionManager(unittest.TestCase):
    """Tests deterministic hashing, versioned saving/loading, drift invalidation, and corruption guards."""

    def setUp(self):
        self.sample_df = pd.DataFrame([
            {
                "stay_id": 1001,
                "subject_id": 201,
                "hour_from_intime": 0,
                "heart_rate": 80.0,
                "respiratory_rate": 16.0,
                "spo2": 97.0,
                "fio2": 0.35,
                "peep": 5.0,
                "tidal_volume": 440.0,
                "instant_deterioration": 0,
                "target_deterioration_lead": 0,
            },
            {
                "stay_id": 1001,
                "subject_id": 201,
                "hour_from_intime": 1,
                "heart_rate": 86.0,
                "respiratory_rate": 22.0,
                "spo2": 91.0,
                "fio2": 0.60,
                "peep": 8.0,
                "tidal_volume": 430.0,
                "instant_deterioration": 0,
                "target_deterioration_lead": 1,
            },
        ])
        self.sample_cfg = {"lookahead_hours": 4, "min_age": 18, "ffill_limit": 6}

    def test_deterministic_hashing(self):
        """Verifies identical DataFrames and reordered config keys produce identical SHA-256 digests."""
        df_copy = self.sample_df.copy()
        self.assertEqual(
            DatasetVersionManager.compute_dataframe_hash(self.sample_df),
            DatasetVersionManager.compute_dataframe_hash(df_copy),
        )

        df_modified = self.sample_df.copy()
        df_modified.loc[0, "spo2"] = 95.0
        self.assertNotEqual(
            DatasetVersionManager.compute_dataframe_hash(self.sample_df),
            DatasetVersionManager.compute_dataframe_hash(df_modified),
        )

        cfg_a = {"b": 2, "a": 1}
        cfg_b = {"a": 1, "b": 2}
        self.assertEqual(
            DatasetVersionManager.compute_config_hash(cfg_a),
            DatasetVersionManager.compute_config_hash(cfg_b),
        )

    def test_save_list_and_load_pinned_or_latest_version(self):
        """Verifies versioned save, metadata manifest accuracy, version listing, and loading."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = DatasetVersionManager(cache_dir=tmpdir)

            m1 = mgr.save_version(self.sample_df, version_tag="v1.0", config=self.sample_cfg)
            self.assertEqual(m1["row_count"], 2)
            self.assertEqual(m1["unique_stays"], 1)
            self.assertEqual(m1["unique_patients"], 1)
            self.assertAlmostEqual(m1["positive_prevalence"], 0.5)

            m2 = mgr.save_version(self.sample_df, version_tag="v2.0", config=self.sample_cfg)
            self.assertEqual(mgr.get_latest_version_tag(), "v2.0")
            self.assertEqual([v["version_tag"] for v in mgr.list_versions()], ["v1.0", "v2.0"])

            loaded_latest, manifest_latest = mgr.load_version("latest", expected_config=self.sample_cfg)
            self.assertEqual(manifest_latest["version_tag"], "v2.0")
            self.assertEqual(len(loaded_latest), 2)

            loaded_v1, manifest_v1 = mgr.load_version("v1.0", expected_config=self.sample_cfg)
            self.assertEqual(manifest_v1["version_tag"], "v1.0")
            self.assertEqual(len(loaded_v1), 2)

    def test_load_or_build_cache_hit_and_config_drift_invalidation(self):
        """Verifies cache hit avoids rebuild and config drift triggers clean rebuild."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = DatasetVersionManager(cache_dir=tmpdir)
            calls = {"count": 0}

            def builder():
                calls["count"] += 1
                return self.sample_df

            # First call: miss -> builds and caches
            _, _, hit1 = mgr.load_or_build(builder, config={"lookahead_hours": 4})
            self.assertFalse(hit1)
            self.assertEqual(calls["count"], 1)

            # Second call with identical config: cache hit
            _, _, hit2 = mgr.load_or_build(builder, config={"lookahead_hours": 4})
            self.assertTrue(hit2)
            self.assertEqual(calls["count"], 1)

            # Third call with drifted config: invalidated -> rebuilds
            _, _, hit3 = mgr.load_or_build(builder, config={"lookahead_hours": 6})
            self.assertFalse(hit3)
            self.assertEqual(calls["count"], 2)

    def test_corrupted_csv_and_invalid_schema_rejected(self):
        """Verifies SHA-256 integrity guard and schema contract guard reject tampered caches."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = DatasetVersionManager(cache_dir=tmpdir)
            mgr.save_version(self.sample_df, version_tag="v_safe", config=self.sample_cfg)

            # Corrupt cached CSV content on disk
            csv_path = Path(tmpdir) / "v_safe" / "cohort.csv"
            corrupted_df = self.sample_df.drop(columns=["spo2"])
            corrupted_df.to_csv(csv_path, index=False)

            hit, reason, df_out, _ = mgr.validate_cached_version("v_safe")
            self.assertFalse(hit)
            self.assertIsNone(df_out)
            self.assertIn("SHA-256 mismatch", reason)

            with self.assertRaises(ValueError):
                mgr.load_version("v_safe")

            # Also verify save_version refuses schema-invalid DataFrame up front
            with self.assertRaises(ValueError):
                mgr.save_version(corrupted_df, version_tag="v_bad")

            # Verify schema guard catches bad CSV even if hash were spoofed
            manifest_path = Path(tmpdir) / "v_safe" / "manifest.json"
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            manifest["file_sha256"] = DatasetVersionManager._compute_file_sha256(csv_path)
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f)

            hit2, reason2, _, _ = mgr.validate_cached_version("v_safe")
            self.assertFalse(hit2)
            self.assertIn("failed schema validation", reason2)


if __name__ == "__main__":
    unittest.main()
