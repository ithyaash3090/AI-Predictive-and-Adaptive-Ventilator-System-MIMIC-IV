"""
Unit tests for automated model saving and artifact versioning in outputs/models/
(Task 7.8 in src/models/trainer.py).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import (
    ModelArtifactManager,
    build_logistic_baseline,
    list_versioned_artifacts,
    load_versioned_model_artifact,
    save_versioned_model_artifact,
)


class TestModelArtifactVersioning(unittest.TestCase):
    """Verify deterministic model artifact versioning, manifest updates, and schema checks."""

    def test_round_trip_save_load_and_version_increment(self):
        rng = np.random.default_rng(42)
        X = rng.normal(0.0, 1.0, size=(60, 3))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        features = ["spo2", "driving_pressure", "respiratory_rate"]

        m1 = build_logistic_baseline(random_state=42).fit(X, y)
        m2 = build_logistic_baseline(C=0.5, random_state=42).fit(X, y)

        with tempfile.TemporaryDirectory() as tmp_dir:
            meta_v1 = save_versioned_model_artifact(
                model=m1,
                model_name="Logistic Regression",
                feature_names=features,
                artifact_dir=tmp_dir,
                metrics={"auroc": 0.85},
                calibrated_threshold=0.72,
            )
            self.assertEqual(meta_v1["version"], "v1")
            self.assertTrue((Path(tmp_dir) / meta_v1["artifact_file"]).is_file())
            self.assertTrue((Path(tmp_dir) / meta_v1["meta_file"]).is_file())

            meta_v2 = save_versioned_model_artifact(
                model=m2,
                model_name="Logistic Regression",
                feature_names=features,
                artifact_dir=tmp_dir,
                metrics={"auroc": 0.88},
                calibrated_threshold=0.75,
            )
            self.assertEqual(meta_v2["version"], "v2")

            listing = list_versioned_artifacts(artifact_dir=tmp_dir, model_name="Logistic Regression")
            self.assertEqual(listing["latest_version"], "v2")
            self.assertEqual(len(listing["versions"]), 2)

            loaded_latest, loaded_meta = load_versioned_model_artifact(
                model_name="Logistic Regression",
                version="latest",
                artifact_dir=tmp_dir,
                expected_features=features,
            )
            self.assertEqual(loaded_meta["version"], "v2")
            np.testing.assert_allclose(loaded_latest.predict_proba(X), m2.predict_proba(X), atol=1e-6)

            loaded_v1, meta_1_loaded = load_versioned_model_artifact(
                model_name="Logistic Regression",
                version="v1",
                artifact_dir=tmp_dir,
                expected_features=features,
            )
            self.assertEqual(meta_1_loaded["version"], "v1")
            np.testing.assert_allclose(loaded_v1.predict_proba(X), m1.predict_proba(X), atol=1e-6)

            manifest = json.loads((Path(tmp_dir) / "manifest.json").read_text(encoding="utf-8"))
            self.assertIn("logistic_regression", manifest["models"])

    def test_schema_mismatch_and_missing_artifact_raise(self):
        rng = np.random.default_rng(7)
        X = rng.normal(0.0, 1.0, size=(30, 2))
        y = (X[:, 0] > 0).astype(int)
        model = build_logistic_baseline(random_state=42).fit(X, y)

        with tempfile.TemporaryDirectory() as tmp_dir:
            mgr = ModelArtifactManager(artifact_dir=tmp_dir)
            mgr.save_artifact(model=model, model_name="XGBoost", feature_names=["a", "b"])

            with self.assertRaises(ValueError):
                mgr.load_artifact("XGBoost", version="v1", expected_features=["a", "wrong"])

            with self.assertRaises(FileNotFoundError):
                mgr.load_artifact("XGBoost", version="v99")

            with self.assertRaises(FileNotFoundError):
                mgr.load_artifact("NonexistentModel")


if __name__ == "__main__":
    unittest.main()
