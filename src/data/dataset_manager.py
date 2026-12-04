"""
Reproducible Cohort Caching & Dataset Versioning Manager.

Provides deterministic SHA-256 content fingerprinting, versioned cohort artifact
persistence with JSON provenance manifests, configuration drift invalidation,
and schema integrity verification on cache reads.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import pandas as pd

from src.data.schemas import validate_cohort_dataframe

DEFAULT_CACHE_ROOT = Path(__file__).resolve().parent.parent.parent / "outputs" / "cohort_cache"


class DatasetVersionManager:
    """
    Manages reproducible dataset versions and schema-verified local caching.
    """

    def __init__(self, cache_dir: Union[str, Path] = DEFAULT_CACHE_ROOT):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.cache_dir / "registry.json"

    @staticmethod
    def compute_dataframe_hash(df: pd.DataFrame) -> str:
        """Computes a deterministic SHA-256 hash over DataFrame column names and row values."""
        hasher = hashlib.sha256()
        hasher.update(("|".join(str(c) for c in df.columns)).encode("utf-8"))
        hasher.update(f"|shape={df.shape[0]}x{df.shape[1]}|".encode("utf-8"))

        if not df.empty:
            row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
            hasher.update(row_hashes.tobytes())

        return hasher.hexdigest()

    @staticmethod
    def compute_config_hash(config: Optional[Dict[str, Any]]) -> str:
        """Computes a deterministic SHA-256 hash over canonical JSON configuration."""
        normalized = json.dumps(config or {}, sort_keys=True, default=str)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    @staticmethod
    def _compute_file_sha256(file_path: Path) -> str:
        """Computes SHA-256 checksum over persisted file bytes."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _version_dir(self, version_tag: str) -> Path:
        safe_tag = version_tag.strip().replace("/", "_").replace("\\", "_")
        if not safe_tag:
            raise ValueError("version_tag must be a non-empty string.")
        return self.cache_dir / safe_tag

    def _load_registry(self) -> Dict[str, Any]:
        if not self.registry_path.is_file():
            return {"latest": None, "versions": []}
        try:
            with open(self.registry_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except (OSError, json.JSONDecodeError):
            pass
        return {"latest": None, "versions": []}

    def _save_registry(self, registry: Dict[str, Any]) -> None:
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2)

    def save_version(
        self,
        df: pd.DataFrame,
        version_tag: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        require_targets: bool = True,
        target_col: str = "target_deterioration_lead",
    ) -> Dict[str, Any]:
        """
        Validates schema conformity, writes dataset CSV and JSON manifest under
        a versioned folder, and updates the local version registry.
        """
        valid, schema_report = validate_cohort_dataframe(df, require_targets=require_targets)
        if not valid:
            raise ValueError(
                f"Cannot cache dataset version: failed schema contract checks: {schema_report.get('errors')}"
            )

        df_hash = self.compute_dataframe_hash(df)
        cfg_hash = self.compute_config_hash(config)

        if not version_tag:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            version_tag = f"v_{stamp}_{df_hash[:8]}"

        v_dir = self._version_dir(version_tag)
        v_dir.mkdir(parents=True, exist_ok=True)

        csv_path = v_dir / "cohort.csv"
        manifest_path = v_dir / "manifest.json"
        df.to_csv(csv_path, index=False)

        file_sha256 = self._compute_file_sha256(csv_path)
        pos_prev = (
            float(df[target_col].mean())
            if target_col in df.columns and len(df) > 0
            else None
        )

        manifest: Dict[str, Any] = {
            "version_tag": version_tag,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "row_count": int(len(df)),
            "column_count": int(len(df.columns)),
            "unique_stays": int(df["stay_id"].nunique()) if "stay_id" in df.columns else 0,
            "unique_patients": int(df["subject_id"].nunique()) if "subject_id" in df.columns else 0,
            "positive_prevalence": pos_prev,
            "dataframe_sha256": df_hash,
            "file_sha256": file_sha256,
            "config_hash": cfg_hash,
            "config": config or {},
            "csv_filename": csv_path.name,
        }

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        registry = self._load_registry()
        versions = [v for v in registry.get("versions", []) if v.get("version_tag") != version_tag]
        versions.append({
            "version_tag": version_tag,
            "created_at_utc": manifest["created_at_utc"],
            "row_count": manifest["row_count"],
            "unique_stays": manifest["unique_stays"],
            "unique_patients": manifest["unique_patients"],
            "config_hash": cfg_hash,
            "dataframe_sha256": df_hash,
        })
        registry["versions"] = versions
        registry["latest"] = version_tag
        self._save_registry(registry)

        return manifest

    def list_versions(self) -> List[Dict[str, Any]]:
        """Returns registered cohort versions ordered by creation order."""
        registry = self._load_registry()
        return list(registry.get("versions", []))

    def get_latest_version_tag(self) -> Optional[str]:
        """Resolves the latest saved version tag, or None if cache is empty."""
        registry = self._load_registry()
        return registry.get("latest")

    def validate_cached_version(
        self,
        version_tag: Optional[str] = None,
        expected_config: Optional[Dict[str, Any]] = None,
        require_targets: bool = True,
    ) -> Tuple[bool, str, Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
        """
        Inspects a cached version (or 'latest') against artifact existence,
        optional expected config hash, file SHA-256 integrity, and DataFrame schema.

        Returns (is_valid_hit, reason_message, dataframe_or_none, manifest_or_none).
        """
        resolved_tag = self.get_latest_version_tag() if (version_tag is None or version_tag == "latest") else version_tag
        if not resolved_tag:
            return False, "No cached cohort versions found.", None, None

        v_dir = self._version_dir(resolved_tag)
        manifest_path = v_dir / "manifest.json"
        if not manifest_path.is_file():
            return False, f"Manifest missing for version '{resolved_tag}'.", None, None

        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"Corrupted manifest JSON for version '{resolved_tag}': {exc}", None, None

        csv_name = manifest.get("csv_filename", "cohort.csv")
        csv_path = v_dir / csv_name
        if not csv_path.is_file():
            return False, f"Dataset CSV missing for version '{resolved_tag}'.", None, manifest

        if expected_config is not None:
            expected_cfg_hash = self.compute_config_hash(expected_config)
            if manifest.get("config_hash") != expected_cfg_hash:
                return False, "Cache invalidated: configuration hash mismatch.", None, manifest

        actual_file_sha = self._compute_file_sha256(csv_path)
        if manifest.get("file_sha256") != actual_file_sha:
            return False, f"Corrupted cache artifact for '{resolved_tag}': file SHA-256 mismatch.", None, manifest

        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            return False, f"Failed reading cached CSV for '{resolved_tag}': {exc}", None, manifest

        schema_ok, schema_report = validate_cohort_dataframe(df, require_targets=require_targets)
        if not schema_ok:
            return False, f"Cached CSV failed schema validation: {schema_report.get('errors')}", None, manifest

        return True, f"Cache hit verified for version '{resolved_tag}'.", df, manifest

    def load_version(
        self,
        version_tag: str = "latest",
        expected_config: Optional[Dict[str, Any]] = None,
        require_targets: bool = True,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Loads a verified cohort version (pinned tag or 'latest'), raising ValueError
        if missing, invalidated by config drift, corrupted, or schema-invalid.
        """
        hit, reason, df, manifest = self.validate_cached_version(
            version_tag=version_tag,
            expected_config=expected_config,
            require_targets=require_targets,
        )
        if not hit or df is None or manifest is None:
            raise ValueError(reason)
        return df, manifest

    def load_or_build(
        self,
        builder_fn: Callable[[], pd.DataFrame],
        config: Optional[Dict[str, Any]] = None,
        version_tag: Optional[str] = None,
        require_targets: bool = True,
    ) -> Tuple[pd.DataFrame, Dict[str, Any], bool]:
        """
        Returns (df, manifest, from_cache). Uses cached version matching config when
        valid; otherwise invokes builder_fn(), saves a fresh version, and returns it.
        """
        check_tag = version_tag or "latest"
        hit, _, df, manifest = self.validate_cached_version(
            version_tag=check_tag,
            expected_config=config,
            require_targets=require_targets,
        )
        if hit and df is not None and manifest is not None:
            return df, manifest, True

        built_df = builder_fn()
        new_manifest = self.save_version(
            built_df,
            version_tag=version_tag,
            config=config,
            require_targets=require_targets,
        )
        return built_df, new_manifest, False
