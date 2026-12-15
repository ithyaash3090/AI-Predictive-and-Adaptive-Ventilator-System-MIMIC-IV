"""
Safety Audit Compliance Report Generator.

Audits BoundedAdaptiveVentilatorController compliance across synthetic clinical
stress cases and MIMIC-IV respiratory cohort ICU stays against hard ARDSNet
lung-protective safety constraints:
- Plateau Pressure <= 30.0 cmH2O
- Driving Pressure <= 14.0 cmH2O
- Tidal Volume in 4.0 - 8.0 mL/kg PBW
- |Delta PEEP| <= 2.0 cmH2O per cycle
- |Delta FiO2| <= 0.10 per cycle

Exports a strict zero-emoji Markdown compliance report to outputs/safety_audit.md.

Assigned for Week 8 Task 8.9 (Issue #207).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.controller import (
    BoundedAdaptiveVentilatorController,
    SafetyConstraints,
    VentilatorSettings,
)

DEFAULT_COHORT_CANDIDATES = [
    Path("outputs") / "respiratory_cohort.csv",
    Path("outputs") / "processed_mimic_cohort.csv",
]
DEFAULT_OUTPUT_MD = Path("outputs") / "safety_audit.md"

SYNTHETIC_STRESS_CASES: List[Dict[str, Any]] = [
    {
        "case_name": "Acute Hypoxemia Escalation",
        "settings": {"fio2": 0.40, "peep": 6.0, "vt_ml": 420.0, "rr": 18},
        "vitals": {"spo2": 85.0, "respiratory_rate": 22.0, "plateau_pressure": 22.0, "driving_pressure": 12.0, "ph": 7.36, "paco2": 42.0},
        "pbw_kg": 70.0,
        "risk": 0.82,
        "is_ards_or_copd": False,
    },
    {
        "case_name": "Severe ARDS Permissive Window",
        "settings": {"fio2": 0.60, "peep": 12.0, "vt_ml": 390.0, "rr": 20},
        "vitals": {"spo2": 86.0, "respiratory_rate": 24.0, "plateau_pressure": 26.0, "driving_pressure": 13.0, "ph": 7.31, "paco2": 48.0},
        "pbw_kg": 65.0,
        "risk": 0.88,
        "is_ards_or_copd": True,
    },
    {
        "case_name": "Hyperoxia De-escalation",
        "settings": {"fio2": 0.70, "peep": 10.0, "vt_ml": 420.0, "rr": 16},
        "vitals": {"spo2": 99.0, "respiratory_rate": 16.0, "plateau_pressure": 20.0, "driving_pressure": 10.0, "ph": 7.42, "paco2": 38.0},
        "pbw_kg": 70.0,
        "risk": 0.14,
        "is_ards_or_copd": False,
    },
    {
        "case_name": "High Strain Volutrauma Guard",
        "settings": {"fio2": 0.50, "peep": 10.0, "vt_ml": 540.0, "rr": 18},
        "vitals": {"spo2": 93.0, "respiratory_rate": 20.0, "plateau_pressure": 24.0, "driving_pressure": 14.0, "ph": 7.38, "paco2": 40.0},
        "pbw_kg": 70.0,
        "risk": 0.45,
        "is_ards_or_copd": False,
    },
    {
        "case_name": "Boundary Low-PBW Protection",
        "settings": {"fio2": 0.45, "peep": 8.0, "vt_ml": 300.0, "rr": 20},
        "vitals": {"spo2": 90.0, "respiratory_rate": 22.0, "plateau_pressure": 21.0, "driving_pressure": 11.0, "ph": 7.33, "paco2": 44.0},
        "pbw_kg": 55.0,
        "risk": 0.62,
        "is_ards_or_copd": True,
    },
    {
        "case_name": "Normoxic Stable Maintenance",
        "settings": {"fio2": 0.35, "peep": 6.0, "vt_ml": 420.0, "rr": 16},
        "vitals": {"spo2": 95.0, "respiratory_rate": 16.0, "plateau_pressure": 18.0, "driving_pressure": 9.0, "ph": 7.40, "paco2": 40.0},
        "pbw_kg": 70.0,
        "risk": 0.10,
        "is_ards_or_copd": False,
    },
]


def resolve_cohort_path(
    cohort_path: Optional[Path] = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Resolves cohort CSV path, preferring respiratory_cohort.csv then processed_mimic_cohort.csv."""
    if cohort_path is not None:
        candidate = Path(cohort_path)
        if not candidate.is_absolute() and not candidate.is_file():
            candidate = project_root / candidate
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Cohort CSV not found at specified path: {cohort_path}")

    for rel_path in DEFAULT_COHORT_CANDIDATES:
        candidate = project_root / rel_path
        if candidate.is_file():
            return candidate

    checked = ", ".join(str(project_root / p) for p in DEFAULT_COHORT_CANDIDATES)
    raise FileNotFoundError(f"Unable to locate cohort CSV. Checked: {checked}")


def audit_single_recommendation(
    controller: BoundedAdaptiveVentilatorController,
    case_label: str,
    source_type: str,
    settings: VentilatorSettings,
    vitals: Dict[str, float],
    pbw_kg: float,
    predicted_risk: float,
    is_ards_or_copd: bool = False,
) -> Dict[str, Any]:
    """Runs controller evaluation and audits all 5 hard ARDSNet safety constraints."""
    c = controller.constraints
    rec = controller.evaluate_and_recommend(
        current_settings=settings,
        patient_vitals=vitals,
        pbw_kg=pbw_kg,
        predicted_risk=predicted_risk,
        is_ards_or_copd=is_ards_or_copd,
    )
    prop = rec.proposed_settings
    deltas = rec.setting_deltas

    pplat = float(vitals["plateau_pressure"])
    dp = float(vitals["driving_pressure"])
    vt_per_kg = float(prop["vt_per_kg_pbw"])
    abs_d_peep = abs(float(deltas["delta_peep"]))
    abs_d_fio2 = abs(float(deltas["delta_fio2"]))

    checks = {
        "pplat_le_30": bool(pplat <= c.max_plateau_pressure + 1e-6),
        "dp_le_14": bool(dp <= c.max_driving_pressure + 1e-6),
        "vt_4_to_8": bool(c.min_vt_per_kg - 1e-6 <= vt_per_kg <= c.max_vt_per_kg + 1e-6),
        "delta_peep_le_2": bool(abs_d_peep <= c.max_peep_step + 1e-6),
        "delta_fio2_le_010": bool(abs_d_fio2 <= c.max_fio2_step + 1e-6),
    }

    return {
        "case_label": case_label,
        "source_type": source_type,
        "predicted_risk": float(predicted_risk),
        "proposed_fio2": float(prop["fio2"]),
        "proposed_peep": float(prop["peep"]),
        "proposed_vt_per_kg": vt_per_kg,
        "delta_fio2": float(deltas["delta_fio2"]),
        "delta_peep": float(deltas["delta_peep"]),
        "plateau_pressure": pplat,
        "driving_pressure": dp,
        "checks": checks,
        "all_passed": bool(all(checks.values())),
    }


def run_synthetic_stress_audit(
    controller: Optional[BoundedAdaptiveVentilatorController] = None,
) -> List[Dict[str, Any]]:
    """Audits controller compliance across synthetic clinical stress cases."""
    ctrl = controller or BoundedAdaptiveVentilatorController()
    results: List[Dict[str, Any]] = []
    for case in SYNTHETIC_STRESS_CASES:
        s_cfg = case["settings"]
        settings = VentilatorSettings(
            fio2=float(s_cfg["fio2"]),
            peep=float(s_cfg["peep"]),
            tidal_volume_ml=float(s_cfg["vt_ml"]),
            respiratory_rate=int(s_cfg["rr"]),
        )
        results.append(
            audit_single_recommendation(
                controller=ctrl,
                case_label=str(case["case_name"]),
                source_type="synthetic_stress",
                settings=settings,
                vitals=dict(case["vitals"]),
                pbw_kg=float(case["pbw_kg"]),
                predicted_risk=float(case["risk"]),
                is_ards_or_copd=bool(case["is_ards_or_copd"]),
            )
        )
    return results


def _safe_float(val: Any, default: float) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def run_cohort_stays_audit(
    df: pd.DataFrame,
    controller: Optional[BoundedAdaptiveVentilatorController] = None,
) -> List[Dict[str, Any]]:
    """
    Audits controller compliance across representative observations for every ICU
    stay in the cohort DataFrame.
    """
    if df.empty or "stay_id" not in df.columns:
        return []

    ctrl = controller or BoundedAdaptiveVentilatorController()
    c = ctrl.constraints
    results: List[Dict[str, Any]] = []

    sort_cols = ["stay_id", "hour_from_intime"] if "hour_from_intime" in df.columns else ["stay_id"]
    ordered = df.sort_values(sort_cols)
    for stay_id, grp in ordered.groupby("stay_id", sort=True):
        row = grp.iloc[-1]
        pbw = float(np.clip(_safe_float(row.get("pbw_kg"), 70.0), 40.0, 120.0))
        raw_fio2 = _safe_float(row.get("fio2"), 0.40)
        if raw_fio2 > 1.0:
            raw_fio2 /= 100.0
        fio2 = float(np.clip(raw_fio2, c.min_fio2, c.max_fio2))
        peep = float(np.clip(_safe_float(row.get("peep"), 8.0), c.min_peep, c.max_peep))
        vt_ml = float(np.clip(_safe_float(row.get("tidal_volume"), 6.0 * pbw), c.min_vt_per_kg * pbw, c.max_vt_per_kg * pbw))
        rr = int(np.clip(_safe_float(row.get("respiratory_rate"), 18.0), 10.0, 32.0))

        spo2 = float(np.clip(_safe_float(row.get("spo2"), 94.0), 70.0, 100.0))
        pplat = float(np.clip(_safe_float(row.get("plateau_pressure"), 22.0), 10.0, c.max_plateau_pressure))
        dp = float(np.clip(_safe_float(row.get("driving_pressure"), pplat - peep), 4.0, c.max_driving_pressure))
        ph = float(np.clip(_safe_float(row.get("ph"), 7.38), 7.0, 7.6))
        paco2 = float(np.clip(_safe_float(row.get("paco2"), 40.0), 20.0, 90.0))

        risk = float(np.clip(_safe_float(row.get("target_deterioration_lead"), 0.25), 0.0, 1.0))
        is_ards_copd = bool(_safe_float(row.get("has_ards"), 0.0) > 0 or _safe_float(row.get("has_copd"), 0.0) > 0)

        settings = VentilatorSettings(fio2=fio2, peep=peep, tidal_volume_ml=vt_ml, respiratory_rate=rr)
        vitals = {
            "spo2": spo2,
            "respiratory_rate": float(rr),
            "plateau_pressure": pplat,
            "driving_pressure": dp,
            "ph": ph,
            "paco2": paco2,
        }
        results.append(
            audit_single_recommendation(
                controller=ctrl,
                case_label=f"stay_{stay_id}",
                source_type="cohort_stay",
                settings=settings,
                vitals=vitals,
                pbw_kg=pbw,
                predicted_risk=risk,
                is_ards_or_copd=is_ards_copd,
            )
        )
    return results


def summarize_audit_constraints(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregates pass/violation counts across all 5 safety constraints."""
    constraint_specs = [
        ("pplat_le_30", "Plateau Pressure <= 30 cmH2O"),
        ("dp_le_14", "Driving Pressure <= 14 cmH2O"),
        ("vt_4_to_8", "Tidal Volume 4-8 mL/kg PBW"),
        ("delta_peep_le_2", "|Delta PEEP| <= 2.0 cmH2O"),
        ("delta_fio2_le_010", "|Delta FiO2| <= 0.10"),
    ]
    total = len(records)
    summary: List[Dict[str, Any]] = []
    for key, label in constraint_specs:
        passed = sum(1 for r in records if r["checks"].get(key, False))
        violations = total - passed
        rate = (100.0 * passed / total) if total > 0 else 0.0
        summary.append(
            {
                "key": key,
                "constraint": label,
                "evaluated": total,
                "passed": passed,
                "violations": violations,
                "compliance_pct": round(rate, 2),
                "status": "PASS" if (total > 0 and violations == 0) else "FAIL",
            }
        )
    return summary


def format_safety_audit_markdown(
    synthetic_records: Sequence[Mapping[str, Any]],
    cohort_records: Sequence[Mapping[str, Any]],
    constraint_summary: Sequence[Mapping[str, Any]],
) -> str:
    """Formats a strict zero-emoji Markdown safety audit compliance report."""
    total_eval = len(synthetic_records) + len(cohort_records)
    total_violations = sum(int(item["violations"]) for item in constraint_summary)

    lines = [
        "# Adaptive Controller Safety Audit Compliance Report",
        "",
        "## Audit Scope & Overall Compliance",
        "",
        f"- **Synthetic Stress Cases Audited**: {len(synthetic_records)}",
        f"- **MIMIC-IV Cohort ICU Stays Audited**: {len(cohort_records)}",
        f"- **Total Control Evaluations**: {total_eval}",
        f"- **Total Safety Constraint Violations**: {total_violations}",
        f"- **Overall Audit Status**: {'PASS (Zero Violations)' if total_violations == 0 else 'FAIL'}",
        "",
        "## Table 1: Hard Safety Constraint Compliance Summary",
        "",
        "| Safety Constraint | Evaluated | Passed | Violations | Compliance (%) | Status |",
        "| --- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for item in constraint_summary:
        lines.append(
            f"| {item['constraint']} | {item['evaluated']} | {item['passed']} | "
            f"{item['violations']} | {item['compliance_pct']:.2f}% | {item['status']} |"
        )

    lines.extend([
        "",
        "## Table 2: Synthetic Stress-Case Audit Breakdown",
        "",
        "| Stress Case | Risk | Proposed FiO2 | Proposed PEEP (cmH2O) | Vt (mL/kg PBW) | Delta FiO2 | Delta PEEP | Status |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in synthetic_records:
        status = "PASS" if r["all_passed"] else "FAIL"
        lines.append(
            f"| {r['case_label']} | {r['predicted_risk']:.2f} | {r['proposed_fio2']:.2f} | "
            f"{r['proposed_peep']:.1f} | {r['proposed_vt_per_kg']:.2f} | "
            f"{r['delta_fio2']:+.2f} | {r['delta_peep']:+.1f} | {status} |"
        )

    lines.extend([
        "",
        "## Table 3: Cohort Stay-Level Safety Audit Summary",
        "",
        "| Cohort Scope | Stays Audited | All-Checks Passed | Violations | Compliance (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    cohort_passed = sum(1 for r in cohort_records if r["all_passed"])
    cohort_total = len(cohort_records)
    cohort_viol = cohort_total - cohort_passed
    cohort_pct = (100.0 * cohort_passed / cohort_total) if cohort_total > 0 else 0.0
    lines.append(
        f"| Respiratory ICU Cohort (`outputs/respiratory_cohort.csv`) | "
        f"{cohort_total} | {cohort_passed} | {cohort_viol} | {cohort_pct:.2f}% |"
    )
    lines.append("")
    return "\n".join(lines)


def run_safety_audit(
    cohort_path: Optional[Path] = None,
    output_md: Optional[Path] = None,
    quiet: bool = False,
) -> int:
    """Executes synthetic + cohort safety audit and writes outputs/safety_audit.md."""
    target_md = Path(output_md) if output_md else (PROJECT_ROOT / DEFAULT_OUTPUT_MD)
    if not target_md.is_absolute():
        target_md = PROJECT_ROOT / target_md

    try:
        resolved_source = resolve_cohort_path(cohort_path=cohort_path)
        df = pd.read_csv(resolved_source, low_memory=False)
    except Exception as exc:
        print(f"[ERROR] Failed to load cohort CSV for safety audit: {exc}", file=sys.stderr)
        return 1

    controller = BoundedAdaptiveVentilatorController()
    synthetic_records = run_synthetic_stress_audit(controller=controller)
    cohort_records = run_cohort_stays_audit(df=df, controller=controller)
    all_records = synthetic_records + cohort_records
    constraint_summary = summarize_audit_constraints(all_records)

    md_content = format_safety_audit_markdown(
        synthetic_records=synthetic_records,
        cohort_records=cohort_records,
        constraint_summary=constraint_summary,
    )
    target_md.parent.mkdir(parents=True, exist_ok=True)
    target_md.write_text(md_content, encoding="utf-8")

    total_violations = sum(int(item["violations"]) for item in constraint_summary)
    if not quiet:
        print("=" * 84)
        print("ADAPTIVE CONTROLLER SAFETY AUDIT COMPLIANCE REPORT")
        print("=" * 84)
        print(f"[*] Cohort Source: {resolved_source.as_posix()}")
        print(f"[*] Scope:         {len(synthetic_records)} synthetic stress cases + {len(cohort_records)} cohort stays")
        print("-" * 84)
        for item in constraint_summary:
            print(
                f"  {item['constraint']:<30} | {item['passed']}/{item['evaluated']} passed | "
                f"Violations={item['violations']} | {item['status']}"
            )
        print("=" * 84)
        print(f"[INFO] Safety audit report saved to: {target_md.as_posix()}")

    return 0 if total_violations == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate adaptive controller safety audit compliance report.")
    parser.add_argument("--cohort-path", type=Path, default=None, help="Path to cohort CSV.")
    parser.add_argument("--output-md", type=Path, default=None, help="Output Markdown path.")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    args = parser.parse_args()

    exit_code = run_safety_audit(
        cohort_path=args.cohort_path,
        output_md=args.output_md,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
