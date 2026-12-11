"""
Unit tests for model serialization and metadata registry.
Verifies src/models/registry.py across:
- Round-trip joblib serialization and prediction parity
- Structured JSON metadata and deterministic manifest.json persistence
- list_registered_models listing and filtering
- Feature schema compatibility validation on load
- Error handling for missing/corrupted metadata and checksum mismatch
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.registry import (
    MANIFEST_FILENAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    list_registered_models,
    load_model_artifact,
    save_model_artifact,
)


class TestModelRegistry(unittest.TestCase):
    """Test suite for save_model_artifact, load_model_artifact, and list_registered_models."""

    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = rng.normal(size=(40, 3))
        self.y = (self.X[:, 0] + 0.5 * self.X[:, 1] > 0).astype(int)
        self.model = LogisticRegression(random_state=42).fit(self.X, self.y)
        self.features = ["spo2", "fio2", "driving_pressure"]
        self.cv_metrics = {"auroc": 0.935, "auprc": 0.820, "brier": 0.047}

    def test_round_trip_serialization_and_manifest(self):
        """Verify round-trip joblib save/load, prediction parity, and manifest.json."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            reg_dir = Path(tmp_dir) / "registry"
            saved_meta = save_model_artifact(
                model=self.model,
                model_name="xgboost_deterioration",
                version="v1.0.0",
                feature_names=self.features,
                cv_metrics=self.cv_metrics,
                calibrated_threshold=0.38,
                registry_dir=reg_dir,
            )

            self.assertEqual(saved_meta["model_name"], "xgboost_deterioration")
            self.assertEqual(saved_meta["version"], "v1.0.0")
            self.assertEqual(saved_meta["feature_names"], self.features)
            self.assertAlmostEqual(saved_meta["calibrated_threshold"], 0.38)
            self.assertTrue((reg_dir / MANIFEST_FILENAME).is_file())

            # Register a second version to verify deterministic listing
            save_model_artifact(
                model=self.model,
                model_name="xgboost_deterioration",
                version="v1.1.0",
                feature_names=self.features,
                cv_metrics={"auroc": 0.941, "auprc": 0.831, "brier": 0.045},
                calibrated_threshold=0.40,
                registry_dir=reg_dir,
            )

            registered = list_registered_models(reg_dir, model_name="xgboost_deterioration")
            self.assertEqual([r["version"] for r in registered], ["v1.0.0", "v1.1.0"])

            loaded_model, loaded_meta = load_model_artifact(
                model_name="xgboost_deterioration",
                version="v1.0.0",
                registry_dir=reg_dir,
                expected_features=self.features,
            )
            self.assertEqual(loaded_meta["version"], "v1.0.0")
            np.testing.assert_allclose(
                self.model.predict_proba(self.X),
                loaded_model.predict_proba(self.X),
            )

            # Default version=None loads latest version (v1.1.0)
            _, latest_meta = load_model_artifact(
                model_name="xgboost_deterioration",
                registry_dir=reg_dir,
            )
            self.assertEqual(latest_meta["version"], "v1.1.0")

    def test_feature_schema_compatibility_rejected_on_mismatch(self):
        """Verify load_model_artifact raises ValueError if expected_features differ."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            reg_dir = Path(tmp_dir) / "registry"
            save_model_artifact(
                model=self.model,
                model_name="rf_baseline",
                version="v1.0.0",
                feature_names=self.features,
                cv_metrics=self.cv_metrics,
                registry_dir=reg_dir,
            )

            with self.assertRaises(ValueError):
                load_model_artifact(
                    model_name="rf_baseline",
                    version="v1.0.0",
                    registry_dir=reg_dir,
                    expected_features=["spo2", "fio2"],  # Missing driving_pressure
                )

    def test_corrupted_missing_metadata_and_checksum_errors(self):
        """Verify error handling for missing metadata, corrupted JSON, and checksum mismatch."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            reg_dir = Path(tmp_dir) / "registry"
            save_model_artifact(
                model=self.model,
                model_name="lgbm_model",
                version="v1.0.0",
                feature_names=self.features,
                cv_metrics=self.cv_metrics,
                registry_dir=reg_dir,
            )
            ver_dir = reg_dir / "lgbm_model" / "v1.0.0"
            meta_file = ver_dir / METADATA_FILENAME
            art_file = ver_dir / MODEL_FILENAME

            # 1. Corrupted artifact bytes -> SHA-256 mismatch
            orig_bytes = art_file.read_bytes()
            art_file.write_bytes(b"corrupted_model_bytes")
            with self.assertRaises(ValueError):
                load_model_artifact("lgbm_model", "v1.0.0", registry_dir=reg_dir)
            art_file.write_bytes(orig_bytes)

            # 2. Incomplete metadata (missing required key)
            meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
            del meta_data["feature_names"]
            meta_file.write_text(json.dumps(meta_data), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model_artifact("lgbm_model", "v1.0.0", registry_dir=reg_dir)

            # 3. Corrupted JSON syntax
            meta_file.write_text("{not_valid_json", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model_artifact("lgbm_model", "v1.0.0", registry_dir=reg_dir)

            # 4. Missing metadata file
            meta_file.unlink()
            with self.assertRaises(FileNotFoundError):
                load_model_artifact("lgbm_model", "v1.0.0", registry_dir=reg_dir)


if __name__ == "__main__":
    unittest.main()
