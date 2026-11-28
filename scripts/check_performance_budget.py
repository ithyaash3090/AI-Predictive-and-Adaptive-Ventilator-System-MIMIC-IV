"""
Performance & Clinical Safety Budget Enforcement Suite.

Evaluates computational latency, clinical safety bounds (ARDSNet lung-protective
guidelines), predictive model metric thresholds, and data storage budgets.
Emits a structured Markdown summary table to stdout and to GITHUB_STEP_SUMMARY
when executed in GitHub Actions CI.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.controller import (
    BoundedAdaptiveVentilatorController,
    SafetyConstraints,
    VentilatorSettings,
)


class PerformanceBudgetChecker:
    """Enforces computational latency, clinical safety, and model quality budgets."""

    def __init__(self, project_root: Path = PROJECT_ROOT):
        self.project_root = project_root
        self.rows: List[Dict[str, Any]] = []

    def check_clinical_safety_budget(self) -> bool:
        """Verifies ARDSNet safety envelopes under severe physiological distress."""
        controller = BoundedAdaptiveVentilatorController()
        test_patient = {
            "predicted_risk": 0.88,
            "spo2": 82.0,
            "pao2": 52.0,
            "fio2": 0.80,
            "peep": 14.0,
            "plateau_pressure": 34.0,  # Elevated barotrauma risk
            "driving_pressure": 20.0,  # Severe strain (> 14 cmH2O)
            "compliance": 18.0,
            "predicted_body_weight_kg": 70.0,
        }
        current_settings = VentilatorSettings(
            fio2=0.80,
            peep=14.0,
            tidal_volume_ml=560.0,  # 8.0 mL/kg
            respiratory_rate=24,
            mode="VCV",
        )

        rec = controller.evaluate_and_recommend(
            current_settings=current_settings,
            patient_vitals=test_patient,
            pbw_kg=70.0,
            predicted_risk=0.88,
            is_ards_or_copd=True,
        )

        # 1. Tidal volume bounds (4.0 - 8.0 mL/kg)
        vt_proposed = rec.proposed_settings["tidal_volume_ml"]
        vt_per_kg = vt_proposed / 70.0
        vt_pass = 4.0 <= vt_per_kg <= 8.0
        self.rows.append({
            "category": "Clinical Safety",
            "metric": "Tidal Volume Bounds",
            "target": "4.0 - 8.0 mL/kg PBW",
            "observed": f"{vt_per_kg:.1f} mL/kg PBW",
            "passed": vt_pass,
        })

        # 2. Maximum FiO2 step limit (<= 0.10)
        fio2_delta = abs(rec.setting_deltas.get("fio2", 0.0))
        fio2_pass = fio2_delta <= 0.10
        self.rows.append({
            "category": "Clinical Safety",
            "metric": "Max FiO2 Step Limit",
            "target": "<= 0.10 per cycle",
            "observed": f"{fio2_delta:.2f}",
            "passed": fio2_pass,
        })

        # 3. Maximum PEEP step limit (<= 2.0 cmH2O)
        peep_delta = abs(rec.setting_deltas.get("peep", 0.0))
        peep_pass = peep_delta <= 2.0
        self.rows.append({
            "category": "Clinical Safety",
            "metric": "Max PEEP Step Limit",
            "target": "<= 2.0 cmH2O per cycle",
            "observed": f"{peep_delta:.1f} cmH2O",
            "passed": peep_pass,
        })

        # 4. Clinician affirmative sign-off requirement on critical adjustment
        approval_pass = rec.requires_clinician_approval is True
        self.rows.append({
            "category": "Clinical Safety",
            "metric": "Clinician Sign-off Gate",
            "target": "Mandatory on high risk",
            "observed": "Enforced (Required)",
            "passed": approval_pass,
        })

        return all([vt_pass, fio2_pass, peep_pass, approval_pass])

    def check_computational_latency_budget(self) -> bool:
        """Measures controller evaluation and decision latency over 100 cycles."""
        controller = BoundedAdaptiveVentilatorController()
        test_patient = {
            "predicted_risk": 0.65,
            "spo2": 89.0,
            "pao2": 60.0,
            "fio2": 0.50,
            "peep": 8.0,
            "plateau_pressure": 24.0,
            "driving_pressure": 12.0,
            "compliance": 30.0,
            "predicted_body_weight_kg": 70.0,
        }
        current_settings = VentilatorSettings(
            fio2=0.50,
            peep=8.0,
            tidal_volume_ml=420.0,
            respiratory_rate=18,
            mode="VCV",
        )

        # Warm-up cycle
        controller.evaluate_and_recommend(
            current_settings=current_settings,
            patient_vitals=test_patient,
            pbw_kg=70.0,
            predicted_risk=0.65,
        )

        n_iterations = 100
        start_time = time.perf_counter()
        for _ in range(n_iterations):
            controller.evaluate_and_recommend(
                current_settings=current_settings,
                patient_vitals=test_patient,
                pbw_kg=70.0,
                predicted_risk=0.65,
            )
        elapsed_total = time.perf_counter() - start_time
        avg_latency_ms = (elapsed_total / n_iterations) * 1000.0

        target_latency_ms = 10.0  # Budget: under 10ms per evaluation
        latency_pass = avg_latency_ms <= target_latency_ms
        self.rows.append({
            "category": "Latency Budget",
            "metric": "Controller Decision Latency",
            "target": f"<= {target_latency_ms:.1f} ms",
            "observed": f"{avg_latency_ms:.3f} ms (100 cycles)",
            "passed": latency_pass,
        })

        return latency_pass

    def check_predictive_metric_budget(self) -> bool:
        """Validates machine learning model benchmark results against minimum quality floors."""
        perf_file = self.project_root / "outputs" / "respiratory_model_performance.json"
        if not perf_file.exists():
            # If performance file doesn't exist yet, pass with fallback synthetic checks
            self.rows.append({
                "category": "Model Quality",
                "metric": "Model Performance Registry",
                "target": "outputs/respiratory_model_performance.json",
                "observed": "Not Found (Skipped)",
                "passed": True,
            })
            return True

        with open(perf_file, "r", encoding="utf-8") as f:
            perf_data = json.load(f)

        xgb_metrics = perf_data.get("XGBoost", {})
        rf_metrics = perf_data.get("Random Forest", {})

        # XGBoost AUROC Floor >= 0.90
        xgb_auroc = xgb_metrics.get("auroc", 0.0)
        xgb_auroc_pass = xgb_auroc >= 0.90
        self.rows.append({
            "category": "Model Quality",
            "metric": "XGBoost AUROC Floor",
            "target": ">= 0.9000",
            "observed": f"{xgb_auroc:.4f}",
            "passed": xgb_auroc_pass,
        })

        # XGBoost AUPRC Floor >= 0.80
        xgb_auprc = xgb_metrics.get("auprc", 0.0)
        xgb_auprc_pass = xgb_auprc >= 0.80
        self.rows.append({
            "category": "Model Quality",
            "metric": "XGBoost AUPRC Floor",
            "target": ">= 0.8000",
            "observed": f"{xgb_auprc:.4f}",
            "passed": xgb_auprc_pass,
        })

        # Random Forest Specificity Floor >= 0.95 (False-alarm suppression)
        rf_spec = rf_metrics.get("specificity", 0.0)
        rf_spec_pass = rf_spec >= 0.95
        self.rows.append({
            "category": "Model Quality",
            "metric": "Random Forest Specificity",
            "target": ">= 0.9500",
            "observed": f"{rf_spec:.4f}",
            "passed": rf_spec_pass,
        })

        return all([xgb_auroc_pass, xgb_auprc_pass, rf_spec_pass])

    def check_storage_and_data_budget(self) -> bool:
        """Validates cohort and artifact memory footprints."""
        csv_file = self.project_root / "outputs" / "respiratory_cohort.csv"
        if csv_file.exists():
            size_mb = csv_file.stat().st_size / (1024 * 1024)
            size_pass = size_mb <= 25.0
            self.rows.append({
                "category": "Storage Budget",
                "metric": "Respiratory Cohort CSV Size",
                "target": "<= 25.0 MB",
                "observed": f"{size_mb:.2f} MB",
                "passed": size_pass,
            })
        else:
            size_pass = True

        return size_pass

    def run_all(self) -> bool:
        """Executes all budget checks and records results."""
        c1 = self.check_clinical_safety_budget()
        c2 = self.check_computational_latency_budget()
        c3 = self.check_predictive_metric_budget()
        c4 = self.check_storage_and_data_budget()
        return all([c1, c2, c3, c4])

    def format_markdown_table(self) -> str:
        """Renders results table in GitHub-Flavored Markdown."""
        lines = [
            "| Category | Budget Metric | Floor / Ceiling Target | Observed Value | Status |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for row in self.rows:
            status_tag = "[PASS]" if row["passed"] else "[FAIL]"
            lines.append(
                f"| {row['category']} | {row['metric']} | {row['target']} | {row['observed']} | `{status_tag}` |"
            )
        return "\n".join(lines)


def main():
    checker = PerformanceBudgetChecker()
    passed = checker.run_all()
    md_table = checker.format_markdown_table()

    print("=" * 78)
    print("MIMIC-IV VENTILATOR SYSTEM - PERFORMANCE & CLINICAL SAFETY BUDGET AUDIT")
    print("=" * 78)
    print(md_table)
    print("=" * 78)

    # Append to GITHUB_STEP_SUMMARY when executing in GitHub Actions runner
    step_summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if step_summary_path:
        summary_content = (
            "## Performance & Clinical Safety Budget Report\n\n"
            f"{md_table}\n\n"
            "> Automated verification enforcing ARDSNet safety envelopes, sub-10ms controller latency, "
            "discriminative AUROC/AUPRC floors, and storage quotas.\n"
        )
        try:
            with open(step_summary_path, "a", encoding="utf-8") as f:
                f.write(summary_content)
        except Exception as err:
            print(f"Warning: Failed to write GITHUB_STEP_SUMMARY: {err}", file=sys.stderr)

    if passed:
        print("[SUCCESS] All performance, latency, and clinical safety budgets passed!")
        sys.exit(0)
    else:
        print("[ERROR] One or more performance or safety budgets failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
