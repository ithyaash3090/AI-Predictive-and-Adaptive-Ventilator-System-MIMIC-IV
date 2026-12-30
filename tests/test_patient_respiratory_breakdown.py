"""
Unit and integration tests for per-patient respiratory screening, disease breakdown,
MIMIC-IV ICD comparison, and FastAPI diagnosis lookup (Option A workflow).
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from extract_respiratory_cohort import (
    classify_primary_respiratory_disease,
    extract_detailed_respiratory_diagnoses,
)
from run_phase1_respiratory_pipeline import (
    analyze_physiological_signature,
    diagnose_patient_by_id,
    format_patient_diagnosis_report,
    main as pipeline_main,
)
from src.web.app import app


class TestPatientRespiratoryBreakdown(unittest.TestCase):
    """Validates ICD taxonomy safety, single-patient diagnosis, and API endpoints."""

    def test_detailed_icd_taxonomy_excludes_hazards_and_history_and_tags_malignancy(self):
        """Verifies 'hazards' is not matched as ARDS, history is ignored, and lung malignancy is unstaged."""
        diag_df = pd.DataFrame([
            {"subject_id": 1, "hadm_id": 10, "icd_code": "V1581", "icd_version": 9},
            {"subject_id": 2, "hadm_id": 20, "icd_code": "V1011", "icd_version": 9},
            {"subject_id": 3, "hadm_id": 30, "icd_code": "1629", "icd_version": 9},
            {"subject_id": 4, "hadm_id": 40, "icd_code": "49390", "icd_version": 9},
            {"subject_id": 5, "hadm_id": 50, "icd_code": "51882", "icd_version": 9},
        ])
        d_diag_df = pd.DataFrame([
            {
                "icd_code": "V1581",
                "icd_version": 9,
                "long_title": "Personal history of noncompliance with medical treatment, presenting hazards to health",
            },
            {
                "icd_code": "V1011",
                "icd_version": 9,
                "long_title": "Personal history of malignant neoplasm of bronchus and lung",
            },
            {
                "icd_code": "1629",
                "icd_version": 9,
                "long_title": "Malignant neoplasm of bronchus and lung, unspecified",
            },
            {
                "icd_code": "49390",
                "icd_version": 9,
                "long_title": "Asthma, unspecified type, unspecified",
            },
            {
                "icd_code": "51882",
                "icd_version": 9,
                "long_title": "Other pulmonary insufficiency, ARDS",
            },
        ])

        matched = extract_detailed_respiratory_diagnoses(diag_df, d_diag_df, include_thoracic_malignancy=True)
        matched_codes = set(matched["icd_code"].tolist())

        self.assertNotIn("V1581", matched_codes)
        self.assertNotIn("V1011", matched_codes)
        self.assertEqual(matched_codes, {"1629", "49390", "51882"})
        self.assertEqual(
            classify_primary_respiratory_disease("Malignant neoplasm of bronchus and lung, unspecified"),
            "Thoracic / Lung Malignancy (Unstaged in ICD)",
        )
        self.assertEqual(
            classify_primary_respiratory_disease("Personal history of noncompliance presenting hazards to health"),
            "Secondary Pulmonary Compromise",
        )

    def test_analyze_physiological_signature_detects_hypercapnic_and_hypoxemic_drivers(self):
        """Verifies pure physiological mechanism inference without ICD flags."""
        df_obstr = pd.DataFrame([
            {"spo2": 91.0, "pf_ratio": 250.0, "sf_ratio": 240.0, "paco2": 52.0, "ph": 7.29, "respiratory_rate": 28.0, "fio2": 0.45, "peep": 6.0, "driving_pressure": 13.0, "tidal_volume": 440.0, "lactate": 1.4},
            {"spo2": 93.0, "pf_ratio": 280.0, "sf_ratio": 265.0, "paco2": 48.0, "ph": 7.33, "respiratory_rate": 25.0, "fio2": 0.40, "peep": 6.0, "driving_pressure": 12.0, "tidal_volume": 440.0, "lactate": 1.3},
        ])
        res = analyze_physiological_signature(df_obstr)
        self.assertIn("Hypercapnic / Obstructive Airway", res["physiological_signature"])
        self.assertGreaterEqual(len(res["clinical_drivers"]), 2)

    def test_patient_diagnosis_endpoint_valid_thoracic_malignancy_patient(self):
        """End-to-end test via FastAPI /api/patient-diagnosis/{subject_id} for lung malignancy + ARF."""
        client = TestClient(app)
        resp = client.get("/api/patient-diagnosis/10026255")
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()

        self.assertEqual(payload["subject_id"], 10026255)
        self.assertGreaterEqual(payload["stays_evaluated"], 1)
        self.assertTrue(payload["feature_isolation"]["zero_patient_leakage"])
        self.assertTrue(payload["feature_isolation"]["zero_icd_input_leakage"])

        first_stay = payload["stays"][0]
        self.assertIn("respiratory_issue_detected", first_stay["stage1_respiratory_screening"])
        self.assertIn("conditional_respiratory_probabilities", first_stay["stage1_disease_breakdown"])
        gt = first_stay["mimic_ground_truth_comparison"]
        self.assertTrue(gt["gt_is_respiratory"])
        self.assertTrue(gt["has_unstaged_thoracic_malignancy"])
        self.assertIn("Stage 2/Stage 3", gt["staging_availability_note"])
        for rec in first_stay["stage3_ventilator_recommendations"]:
            self.assertTrue(rec["all_safety_passed"])

    def test_cli_patient_diagnosis_asthma_and_error_handling(self):
        """Verifies CLI --patient-id --json on asthma patient and error handling on invalid ID."""
        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            exit_code = pipeline_main(["--patient-id", "10014729", "--json"])
        self.assertEqual(exit_code, 0)

        parsed = json.loads(stdout_buf.getvalue())
        self.assertEqual(parsed["subject_id"], 10014729)
        stay = parsed["stays"][0]
        self.assertEqual(stay["mimic_ground_truth_comparison"]["gt_primary_category"], "Asthma / Bronchospasm")
        self.assertIn("Hypercapnic / Obstructive", stay["stage1_disease_breakdown"]["physiological_signature"])

        # Text formatting renders without errors or emojis
        formatted = format_patient_diagnosis_report(parsed)
        self.assertIn("PATIENT-LEVEL RESPIRATORY SCREENING & DISEASE BREAKDOWN", formatted)
        self.assertIn("Asthma / Bronchospasm", formatted)

        # Invalid IDs fail gracefully via CLI (exit=1) and FastAPI (404)
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            bad_code = pipeline_main(["--patient-id", "99999999"])
        self.assertEqual(bad_code, 1)
        self.assertIn("not found", err_buf.getvalue())

        with self.assertRaises(ValueError):
            diagnose_patient_by_id(10014729, stay_id=99999999)

        client = TestClient(app)
        resp_404 = client.get("/api/patient-diagnosis/99999999")
        self.assertEqual(resp_404.status_code, 404)

    def test_dashboard_and_standalone_diagnosis_endpoints(self):
        """Diagnosis data remains available to API clients after removing the dashboard tab."""
        client = TestClient(app)

        resp_diag_list = client.get("/api/diagnosis-patients")
        self.assertEqual(resp_diag_list.status_code, 200)
        diag_list_json = resp_diag_list.json()
        self.assertGreaterEqual(diag_list_json["total_count"], 50)
        subject_ids = {p["subject_id"] for p in diag_list_json["patients"]}
        self.assertIn(10026255, subject_ids)
        self.assertIn(10014729, subject_ids)
        self.assertIn(10021938, subject_ids)

        resp_patients = client.get("/api/patients")
        self.assertEqual(resp_patients.status_code, 200)
        self.assertGreater(resp_patients.json()["total_count"], 0)

        resp_bench = client.get("/api/benchmark")
        self.assertEqual(resp_bench.status_code, 200)
        self.assertIn("XGBoost", resp_bench.json())

    def test_patient_breakdown_removed_from_dashboard(self):
        html_text = (PROJECT_ROOT / "src" / "web" / "templates" / "dashboard.html").read_text(encoding="utf-8")
        js_text = (PROJECT_ROOT / "src" / "web" / "static" / "dashboard.js").read_text(encoding="utf-8")
        css_text = (PROJECT_ROOT / "src" / "web" / "static" / "styles.css").read_text(encoding="utf-8")

        for token in ("Patient Disease Breakdown", "tab-btn-screening", "pane-screening", "screening-subject-input"):
            self.assertNotIn(token, html_text)
        for token in ("loadDiagnosisSubjects", "analyzePatientById", "/api/diagnosis-patients", "/api/patient-diagnosis/"):
            self.assertNotIn(token, js_text)
        self.assertNotIn(".screening-", css_text)

    def test_admission_diagnoses_support_overlapping_filters(self):
        client = TestClient(app)
        response = client.get("/api/patients")
        self.assertEqual(response.status_code, 200)
        patients = response.json()["patients"]
        match = next(
            patient for patient in patients
            if {"Hypertension", "Lipid disorders"} <= set(patient["diagnosis_groups"])
        )
        for group in ("Hypertension", "Lipid disorders"):
            filtered = client.get("/api/patients", params={"category": f"diagnosis:{group}"})
            self.assertEqual(filtered.status_code, 200)
            matches = filtered.json()["patients"]
            self.assertIn(match["stay_id"], {row["stay_id"] for row in matches})
            self.assertTrue(all(group in row["diagnosis_groups"] for row in matches))

        detail = client.get(f"/api/patient/{match['stay_id']}")
        self.assertEqual(detail.status_code, 200)
        profile = detail.json()["demographics"]
        self.assertEqual(profile["diagnosis_status"], "recorded")
        self.assertEqual(profile["diagnosis_groups"], match["diagnosis_groups"])
        self.assertEqual(set(profile["diagnosis_groups"]), {d["group"] for d in profile["diagnoses"]})
        codes = [(d["icd_version"], d["icd_code"]) for d in profile["diagnoses"]]
        self.assertEqual(len(set(codes)), len(codes))


if __name__ == "__main__":
    unittest.main()
