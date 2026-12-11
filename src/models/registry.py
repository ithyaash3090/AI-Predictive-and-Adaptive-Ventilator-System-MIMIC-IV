"""
Model Serialization and Metadata Registry for MIMIC-IV Ventilator System.
Serializes trained ventilator prediction models (joblib) alongside structured
JSON metadata (model version, feature list, training timestamp, CV metrics,
calibrated threshold, and SHA-256 checksum) and maintains a deterministic
manifest JSON.

Assigned for Week 6 Task 6.11 (Issue #164) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_DIR = PROJECT_ROOT / "outputs" / "models" / "registry"
MANIFEST_FILENAME = "manifest.json"
MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"

REQUIRED_METADATA_KEYS: Tuple[str, ...] = (
    "model_name",
    "version",
    "feature_names",
    "training_timestamp",
    "cv_metrics",
    "calibrated_threshold",
    "artifact_path",
    "sha256",
)


def _compute_sha256(file_path: Path) -> str:
    """Computes hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _validate_metadata_dict(metadata: Any) -> Dict[str, Any]:
    """
    Validates that loaded metadata is a dictionary with all required schema keys,
    valid feature_names list, and valid calibrated_threshold in [0.0, 1.0].
    """
    if not isinstance(metadata, dict):
        raise ValueError("Corrupted metadata: expected a JSON object.")

    missing_keys = [k for k in REQUIRED_METADATA_KEYS if k not in metadata]
    if missing_keys:
        raise ValueError(f"Corrupted or incomplete metadata: missing keys {missing_keys}.")

    features = metadata["feature_names"]
    if not isinstance(features, list) or len(features) == 0 or not all(
        isinstance(f, str) and len(f) > 0 for f in features
    ):
        raise ValueError("Corrupted metadata: 'feature_names' must be a non-empty list of strings.")

    threshold = metadata["calibrated_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(
            f"Corrupted metadata: 'calibrated_threshold' must be in [0.0, 1.0], got {threshold!r}."
        )

    if not isinstance(metadata["cv_metrics"], dict):
        raise ValueError("Corrupted metadata: 'cv_metrics' must be a JSON object.")

    return metadata


def _write_deterministic_manifest(registry_path: Path) -> Path:
    """
    Rebuilds and writes deterministic manifest.json sorted by (model_name, version)
    across all valid registered model version directories.
    """
    entries: List[Dict[str, Any]] = []
    if registry_path.is_dir():
        for model_dir in sorted(registry_path.iterdir(), key=lambda p: p.name):
            if not model_dir.is_dir():
                continue
            for ver_dir in sorted(model_dir.iterdir(), key=lambda p: p.name):
                if not ver_dir.is_dir():
                    continue
                meta_file = ver_dir / METADATA_FILENAME
                if meta_file.is_file():
                    with meta_file.open("r", encoding="utf-8") as f:
                        meta = json.load(f)
                    entries.append({
                        "model_name": meta["model_name"],
                        "version": meta["version"],
                        "training_timestamp": meta["training_timestamp"],
                        "calibrated_threshold": meta["calibrated_threshold"],
                        "n_features": len(meta["feature_names"]),
                        "cv_metrics": meta["cv_metrics"],
                        "metadata_path": str(meta_file),
                        "artifact_path": meta["artifact_path"],
                        "sha256": meta["sha256"],
                    })

    entries.sort(key=lambda e: (e["model_name"], e["version"]))
    manifest = {
        "schema_version": "1.0.0",
        "total_registered_models": len(entries),
        "models": entries,
    }
    manifest_file = registry_path / MANIFEST_FILENAME
    manifest_file.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_file


def save_model_artifact(
    model: Any,
    model_name: str,
    version: str,
    feature_names: Sequence[str],
    cv_metrics: Dict[str, Any],
    calibrated_threshold: float = 0.5,
    registry_dir: Union[str, Path] = DEFAULT_REGISTRY_DIR,
    training_timestamp: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Serializes a trained model with joblib and persists structured JSON metadata
    plus a deterministic manifest.json inside `registry_dir`.
    """
    if not model_name or not isinstance(model_name, str):
        raise ValueError("model_name must be a non-empty string.")
    if not version or not isinstance(version, str):
        raise ValueError("version must be a non-empty string.")
    features = list(feature_names)
    if len(features) == 0 or not all(isinstance(f, str) and len(f) > 0 for f in features):
        raise ValueError("feature_names must be a non-empty sequence of strings.")
    if isinstance(calibrated_threshold, bool) or not (0.0 <= float(calibrated_threshold) <= 1.0):
        raise ValueError(f"calibrated_threshold must be in [0.0, 1.0], got {calibrated_threshold!r}.")
    if not isinstance(cv_metrics, dict):
        raise ValueError("cv_metrics must be a dictionary.")

    reg_path = Path(registry_dir)
    version_dir = reg_path / model_name / version
    version_dir.mkdir(parents=True, exist_ok=True)

    artifact_file = version_dir / MODEL_FILENAME
    joblib.dump(model, artifact_file)
    sha256_hex = _compute_sha256(artifact_file)

    ts = training_timestamp or datetime.now(timezone.utc).isoformat()
    metadata: Dict[str, Any] = {
        "model_name": model_name,
        "version": version,
        "feature_names": features,
        "n_features": len(features),
        "training_timestamp": ts,
        "cv_metrics": cv_metrics,
        "calibrated_threshold": float(calibrated_threshold),
        "artifact_path": str(artifact_file),
        "sha256": sha256_hex,
        "extra_metadata": extra_metadata or {},
    }

    metadata_file = version_dir / METADATA_FILENAME
    metadata_file.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    _write_deterministic_manifest(reg_path)
    return metadata


def list_registered_models(
    registry_dir: Union[str, Path] = DEFAULT_REGISTRY_DIR,
    model_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Lists registered model artifacts from manifest.json (or scans registry_dir),
    optionally filtered by `model_name`.
    """
    reg_path = Path(registry_dir)
    if not reg_path.is_dir():
        return []

    manifest_file = reg_path / MANIFEST_FILENAME
    if manifest_file.is_file():
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            models = list(manifest.get("models", []))
        except json.JSONDecodeError as err:
            raise ValueError(f"Corrupted manifest JSON at {manifest_file}: {err}") from err
    else:
        _write_deterministic_manifest(reg_path)
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        models = list(manifest.get("models", []))

    if model_name is not None:
        models = [m for m in models if m.get("model_name") == model_name]

    models.sort(key=lambda e: (e.get("model_name", ""), e.get("version", "")))
    return models


def load_model_artifact(
    model_name: str,
    version: Optional[str] = None,
    registry_dir: Union[str, Path] = DEFAULT_REGISTRY_DIR,
    expected_features: Optional[Sequence[str]] = None,
    verify_checksum: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Loads a serialized model artifact and validates its JSON metadata,
    SHA-256 checksum, and optional expected feature schema compatibility.
    """
    reg_path = Path(registry_dir)
    model_dir = reg_path / model_name
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model '{model_name}' not found in registry: {reg_path}")

    if version is None:
        registered = list_registered_models(reg_path, model_name=model_name)
        if not registered:
            raise FileNotFoundError(f"No registered versions found for model '{model_name}'.")
        version = registered[-1]["version"]

    version_dir = model_dir / version
    metadata_file = version_dir / METADATA_FILENAME
    if not metadata_file.is_file():
        raise FileNotFoundError(
            f"Missing metadata file for {model_name}@{version}: {metadata_file}"
        )

    try:
        raw_meta = json.loads(metadata_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise ValueError(f"Corrupted JSON in {metadata_file}: {err}") from err

    metadata = _validate_metadata_dict(raw_meta)

    if expected_features is not None:
        expected_list = list(expected_features)
        actual_list = metadata["feature_names"]
        if expected_list != actual_list:
            missing = sorted(set(actual_list) - set(expected_list))
            extra = sorted(set(expected_list) - set(actual_list))
            raise ValueError(
                f"Feature schema mismatch for {model_name}@{version}: "
                f"expected={actual_list}, got={expected_list}, "
                f"missing={missing}, extra={extra}."
            )

    artifact_file = version_dir / MODEL_FILENAME
    if not artifact_file.is_file():
        raise FileNotFoundError(f"Missing model artifact file: {artifact_file}")

    if verify_checksum:
        actual_sha = _compute_sha256(artifact_file)
        if actual_sha != metadata["sha256"]:
            raise ValueError(
                f"Artifact checksum mismatch for {model_name}@{version}: "
                f"expected {metadata['sha256']}, got {actual_sha}."
            )

    model = joblib.load(artifact_file)
    return model, metadata
