"""
Phase 1 End-to-End Integration Test Suite (Task 3.12).

Verifies full interoperability across:
1. End-to-end dataset orchestrator + QC attrition + causal hourly alignment
2. Schema contracts and zero-patient-leakage validation (src/data/schemas.py)
3. Versioned dataset caching and manifest verification (src/data/dataset_manager.py)
4. Physiological-only respiratory baseline evaluation confirming zero diagnosis-elaboration leakage
5. Phase 1 cohort artifacts and sign-off documentation integrity
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from build_dataset import run_dataset_pipeline
from src.data.dataset_manager import DatasetVersionManager
from src.data.extractor import MimicIvExtractor
from src.data.schemas import validate_cohort_dataframe, validate_zero_patient_leakage
from src.models.trainer import PatientGroupKFoldSplitter

DIAGNOSIS_ELABORATION_AND_META_COLS = {
    "subject_id",
    "stay_id",
    "hadm_id",
    "timestamp",
    "gender",
    "primary_respiratory_etiology",
    "has_respiratory_failure",
    "has_ards",
    "has_pneumonia",
    "has_copd",
    "has_sepsis",
    "total_diagnoses",
    "is_respiratory_cohort",
    "instant_deterioration",
    "target_deterioration_lead",
    "deterioration_next_4h",
}


class TestPhase1Integration(unittest.TestCase):
    """End-to-end Phase 1 pipeline verification suite."""

    def test_orchestrator_qc_alignment_caching_and_split_isolation(self):
        """Verifies extraction -> QC -> alignment -> schema -> cache -> zero-leakage CV split."""
        t0 = pd.Timestamp("2026-04-01 00:00:00")

        # 6 synthetic adult stays + 1 pediatric stay to verify QC + 5-fold GroupKFold
        cohort_rows = []
        chart_rows = []
        lab_rows = []
        diag_rows = []

        for idx in range(1, 7):
            stay_id = 9000 + idx
            subj_id = 700 + idx
            hadm_id = 800 + idx
            cohort_rows.append({
                "stay_id": stay_id,
                "subject_id": subj_id,
                "hadm_id": hadm_id,
                "intime": t0,
                "outtime": t0 + pd.Timedelta(hours=6),
                "anchor_age": 50 + idx * 3,
                "gender": "M" if idx % 2 == 0 else "F",
                "pbw_kg": 70.0 if idx % 2 == 0 else 56.0,
            })
            diag_rows.append({
                "hadm_id": hadm_id,
                "has_respiratory_failure": 1 if idx <= 4 else 0,
                "has_ards": 0,
                "has_pneumonia": 0,
                "has_copd": 0,
                "has_sepsis": 0,
            })
            for h in range(6):
                ts = t0 + pd.Timedelta(hours=h)
                spo2_val = 87.0 if (idx <= 3 and h >= 4) else 96.0
                fio2_val = 0.75 if (idx <= 3 and h >= 4) else 0.35
                chart_rows.extend([
                    {"stay_id": stay_id, "charttime": ts, "item_name": "heart_rate", "valuenum": 82.0},
                    {"stay_id": stay_id, "charttime": ts, "item_name": "respiratory_rate", "valuenum": 18.0},
                    {"stay_id": stay_id, "charttime": ts, "item_name": "spo2", "valuenum": spo2_val},
                    {"stay_id": stay_id, "charttime": ts, "item_name": "fio2", "valuenum": fio2_val},
                    {"stay_id": stay_id, "charttime": ts, "item_name": "peep_set", "valuenum": 6.0},
                    {"stay_id": stay_id, "charttime": ts, "item_name": "tidal_volume_set", "valuenum": 420.0},
                ])
            lab_rows.extend([
                {"subject_id": subj_id, "hadm_id": hadm_id, "charttime": t0, "item_name": "ph", "valuenum": 7.38},
                {"subject_id": subj_id, "hadm_id": hadm_id, "charttime": t0, "item_name": "paco2", "valuenum": 41.0},
                {"subject_id": subj_id, "hadm_id": hadm_id, "charttime": t0, "item_name": "pao2", "valuenum": 92.0},
            ])

        # Add 1 pediatric exclusion case (anchor_age = 12 < 18)
        cohort_rows.append({
            "stay_id": 9999,
            "subject_id": 799,
            "hadm_id": 899,
            "intime": t0,
            "outtime": t0 + pd.Timedelta(hours=8),
            "anchor_age": 12,
            "gender": "M",
            "pbw_kg": 45.0,
        })

        ext = MimicIvExtractor()
        ext.load_cohort = MagicMock(return_value=pd.DataFrame(cohort_rows))
        ext.load_comorbidities = MagicMock(return_value=pd.DataFrame(diag_rows))
        ext.extract_chartevents = MagicMock(return_value=pd.DataFrame(chart_rows))
        ext.extract_labevents = MagicMock(return_value=pd.DataFrame(lab_rows))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            out_csv = tmp_path / "processed.csv"
            resp_csv = tmp_path / "resp.csv"

            df_labeled, summary = run_dataset_pipeline(
                output_path=out_csv,
                respiratory_output_path=resp_csv,
                extractor=ext,
            )

            self.assertTrue(summary["schema_validation"]["valid"])
            self.assertEqual(summary["attrition"]["excluded_pediatric_stays"], 1)
            self.assertEqual(summary["attrition"]["final_stays"], 6)

            # Persist through DatasetVersionManager and verify cache hit
            mgr = DatasetVersionManager(cache_dir=tmp_path / "cache")
            cfg = {"lookahead_hours": 4, "min_age": 18}
            manifest = mgr.save_version(df_labeled, version_tag="phase1-test", config=cfg)
            self.assertEqual(manifest["unique_patients"], 6)

            cached_df, loaded_manifest = mgr.load_version("phase1-test", expected_config=cfg)
            self.assertEqual(len(cached_df), len(df_labeled))
            self.assertEqual(loaded_manifest["dataframe_sha256"], manifest["dataframe_sha256"])

            # Verify zero-leakage GroupKFold split across cached Phase 1 dataset
            splitter = PatientGroupKFoldSplitter(n_splits=5)
            splits = splitter.split(cached_df, group_col="subject_id", n_splits=5)
            for tr_idx, val_idx in splits:
                clean, overlap_cnt, _ = validate_zero_patient_leakage(
                    cached_df.iloc[tr_idx], cached_df.iloc[val_idx]
                )
                self.assertTrue(clean)
                self.assertEqual(overlap_cnt, 0)

    def test_persisted_cohorts_and_signoff_report_valid(self):
        """Verifies persisted Phase 1 cohorts pass schema checks and sign-off report exists."""
        full_path = PROJECT_ROOT / "outputs" / "processed_mimic_cohort.csv"
        resp_path = PROJECT_ROOT / "outputs" / "respiratory_cohort.csv"
        signoff_path = PROJECT_ROOT / "outputs" / "phase1_signoff_report.md"

        self.assertTrue(full_path.is_file(), "Missing processed_mimic_cohort.csv")
        self.assertTrue(resp_path.is_file(), "Missing respiratory_cohort.csv")
        self.assertTrue(signoff_path.is_file(), "Missing outputs/phase1_signoff_report.md")

        df_full = pd.read_csv(full_path)
        df_resp = pd.read_csv(resp_path)

        ok_full, rep_full = validate_cohort_dataframe(df_full, require_targets=True)
        ok_resp, rep_resp = validate_cohort_dataframe(df_resp, require_targets=True)
        self.assertTrue(ok_full, f"Full cohort failed schema: {rep_full.get('errors')}")
        self.assertTrue(ok_resp, f"Respiratory cohort failed schema: {rep_resp.get('errors')}")

        self.assertLessEqual(
            set(df_resp["subject_id"].unique()),
            set(df_full["subject_id"].unique()),
        )

        report_text = signoff_path.read_text(encoding="utf-8")
        self.assertIn("Phase 1 Foundation & Data Pipeline Sign-Off Report", report_text)
        self.assertIn("v0.1-phase1-complete", report_text)

    def test_physiological_only_evaluation_excludes_diagnosis_elaboration(self):
        """Verifies respiratory failure prediction works strictly from physiological signals without ICD flags."""
        resp_path = PROJECT_ROOT / "outputs" / "respiratory_cohort.csv"
        df_resp = pd.read_csv(resp_path)

        phys_features = [
            col for col in df_resp.select_dtypes(include=[np.number]).columns
            if col not in DIAGNOSIS_ELABORATION_AND_META_COLS
        ]
        # Confirm all diagnosis elaboration fields are excluded
        for forbidden in ("has_respiratory_failure", "has_ards", "has_pneumonia", "has_copd", "has_sepsis", "instant_deterioration"):
            self.assertNotIn(forbidden, phys_features)
        self.assertGreaterEqual(len(phys_features), 20)

        X = df_resp[phys_features].fillna(0.0).values
        y = df_resp["target_deterioration_lead"].values

        splitter = PatientGroupKFoldSplitter(n_splits=5)
        splits = splitter.split(df_resp, group_col="subject_id", n_splits=5)

        aurocs, accs = [], []
        for tr_idx, val_idx in splits:
            clf = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42)
            clf.fit(X[tr_idx], y[tr_idx])
            probs = clf.predict_proba(X[val_idx])[:, 1]
            aurocs.append(roc_auc_score(y[val_idx], probs))
            accs.append(accuracy_score(y[val_idx], (probs >= 0.5).astype(int)))

        self.assertGreaterEqual(float(np.mean(aurocs)), 0.90)
        self.assertGreaterEqual(float(np.mean(accs)), 0.90)


if __name__ == "__main__":
    unittest.main()
