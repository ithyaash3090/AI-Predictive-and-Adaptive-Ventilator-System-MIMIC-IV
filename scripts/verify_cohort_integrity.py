"""
Automated Cohort Consistency & Referential Integrity Verification Script.
Cross-checks processed CSV outputs (outputs/processed_mimic_cohort.csv and
outputs/respiratory_cohort.csv if present) against raw MIMIC-IV demo tables
(hosp/patients, hosp/admissions, icu/icustays, hosp/diagnoses_icd).
Verifies referential integrity, demographic consistency, temporal monotonicity,
zero duplicate (stay_id, hour_from_intime) pairs, valid deterioration target
values, and src/data/schemas.py contract compliance.

Assigned for Week 3 Task 3.3 (Issue #70) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.schemas import validate_cohort_dataframe

REL_DATASET_DIR = Path("mimic-iv-demo-dataset") / "mimic-iv-clinical-database-demo-2.2"
DEFAULT_PROCESSED_COHORT = Path("outputs") / "processed_mimic_cohort.csv"
DEFAULT_RESPIRATORY_COHORT = Path("outputs") / "respiratory_cohort.csv"
DEFAULT_OUTPUT_MD = Path("outputs") / "cohort_integrity_report.md"


def resolve_table_path(base_dir: Path, rel_table_path: str) -> Optional[Path]:
    """
    Resolves table file path across standard MIMIC-IV distribution layouts:
    - Direct compressed: base_dir / rel_table_path (e.g. hosp/patients.csv.gz)
    - Uncompressed flat: base_dir / rel_table_path.csv
    - Git demo nested: base_dir / folder / stem.csv / stem.csv
    """
    direct = base_dir / rel_table_path
    if direct.is_file():
        return direct

    flat_csv = base_dir / rel_table_path.replace(".csv.gz", ".csv")
    if flat_csv.is_file():
        return flat_csv

    parts = rel_table_path.split("/")
    if len(parts) == 2:
        folder, fname = parts
        stem = fname.replace(".csv.gz", "").replace(".csv", "")
        nested_csv = base_dir / folder / f"{stem}.csv" / f"{stem}.csv"
        if nested_csv.is_file():
            return nested_csv

    return None


def load_raw_reference_tables(base_dir: Path) -> Dict[str, pd.DataFrame]:
    """
    Loads core raw MIMIC-IV reference tables for referential & demographic checks.
    """
    table_specs = {
        "patients": ("hosp/patients.csv.gz", ["subject_id", "gender", "anchor_age"]),
        "admissions": ("hosp/admissions.csv.gz", ["subject_id", "hadm_id"]),
        "icustays": ("icu/icustays.csv.gz", ["subject_id", "hadm_id", "stay_id"]),
        "diagnoses_icd": ("hosp/diagnoses_icd.csv.gz", ["subject_id", "hadm_id", "icd_code"]),
    }

    tables: Dict[str, pd.DataFrame] = {}
    for key, (rel_path, cols) in table_specs.items():
        resolved = resolve_table_path(base_dir, rel_path)
        if resolved is None:
            raise FileNotFoundError(f"Required raw MIMIC-IV table not found: {rel_path} under {base_dir}")
        tables[key] = pd.read_csv(resolved, usecols=cols, low_memory=False)
    return tables


def verify_cohort_against_raw(
    df_cohort: pd.DataFrame,
    raw_tables: Dict[str, pd.DataFrame],
    cohort_name: str = "processed_mimic_cohort.csv",
) -> Tuple[bool, List[Dict[str, Any]]]:
    """
    Runs referential, demographic, temporal, target, and schema integrity checks
    on a single processed cohort DataFrame against raw MIMIC-IV tables.
    Returns (all_passed, check_results_list).
    """
    checks: List[Dict[str, Any]] = []

    def add_check(category: str, name: str, passed: bool, details: str) -> None:
        checks.append({
            "cohort": cohort_name,
            "category": category,
            "check": name,
            "status": "PASS" if passed else "FAIL",
            "passed": passed,
            "details": details,
        })

    df_patients = raw_tables["patients"]
    df_admissions = raw_tables["admissions"]
    df_icustays = raw_tables["icustays"]
    df_diagnoses = raw_tables["diagnoses_icd"]

    # 1. Referential Integrity: subject_id in patients
    proc_subjects = set(df_cohort["subject_id"].dropna().astype(int).unique())
    raw_subjects = set(df_patients["subject_id"].dropna().astype(int).unique())
    orphan_subjects = proc_subjects - raw_subjects
    add_check(
        "Referential",
        "subject_id in hosp/patients",
        len(orphan_subjects) == 0,
        f"{len(proc_subjects)} unique subjects; {len(orphan_subjects)} orphaned",
    )

    # 2. Referential Integrity: hadm_id in admissions
    if "hadm_id" in df_cohort.columns:
        proc_hadms = set(df_cohort["hadm_id"].dropna().astype(int).unique())
        raw_hadms = set(df_admissions["hadm_id"].dropna().astype(int).unique())
        orphan_hadms = proc_hadms - raw_hadms
        add_check(
            "Referential",
            "hadm_id in hosp/admissions",
            len(orphan_hadms) == 0,
            f"{len(proc_hadms)} unique hadm_ids; {len(orphan_hadms)} orphaned",
        )
    else:
        add_check("Referential", "hadm_id in hosp/admissions", False, "Missing hadm_id column")

    # 3. Referential Integrity: stay_id in icustays
    proc_stays = set(df_cohort["stay_id"].dropna().astype(int).unique())
    raw_stays = set(df_icustays["stay_id"].dropna().astype(int).unique())
    orphan_stays = proc_stays - raw_stays
    add_check(
        "Referential",
        "stay_id in icu/icustays",
        len(orphan_stays) == 0,
        f"{len(proc_stays)} unique stay_ids; {len(orphan_stays)} orphaned",
    )

    # 4. Referential Integrity: Diagnoses ICD presence for hadm_ids with total_diagnoses > 0
    if "hadm_id" in df_cohort.columns and "total_diagnoses" in df_cohort.columns:
        diag_hadms_proc = set(
            df_cohort.loc[df_cohort["total_diagnoses"] > 0, "hadm_id"].dropna().astype(int).unique()
        )
        raw_diag_hadms = set(df_diagnoses["hadm_id"].dropna().astype(int).unique())
        missing_diag_hadms = diag_hadms_proc - raw_diag_hadms
        add_check(
            "Referential",
            "hadm_id with diagnoses in hosp/diagnoses_icd",
            len(missing_diag_hadms) == 0,
            f"{len(diag_hadms_proc)} hadm_ids w/ diagnoses; {len(missing_diag_hadms)} missing in raw",
        )

    # 5. Demographic Consistency: gender & anchor_age match hosp/patients
    if "gender" in df_cohort.columns and "age" in df_cohort.columns:
        proc_demo = df_cohort[["subject_id", "gender", "age"]].drop_duplicates(subset=["subject_id"])
        merged_demo = proc_demo.merge(
            df_patients[["subject_id", "gender", "anchor_age"]],
            on="subject_id",
            how="inner",
            suffixes=("_proc", "_raw"),
        )
        gender_mismatch = int(
            (
                merged_demo["gender_proc"].astype(str).str.strip().str.upper()
                != merged_demo["gender_raw"].astype(str).str.strip().str.upper()
            ).sum()
        )
        age_mismatch = int(
            (
                pd.to_numeric(merged_demo["age"], errors="coerce")
                != pd.to_numeric(merged_demo["anchor_age"], errors="coerce")
            ).sum()
        )
        add_check(
            "Demographic",
            "gender matches hosp/patients",
            gender_mismatch == 0 and len(merged_demo) == len(proc_demo),
            f"{len(merged_demo)}/{len(proc_demo)} matched; {gender_mismatch} gender mismatches",
        )
        add_check(
            "Demographic",
            "age matches hosp/patients anchor_age",
            age_mismatch == 0 and len(merged_demo) == len(proc_demo),
            f"{len(merged_demo)}/{len(proc_demo)} matched; {age_mismatch} age mismatches",
        )

    # 6. Temporal Integrity: zero duplicate (stay_id, hour_from_intime) pairs
    dup_pairs = int(df_cohort.duplicated(subset=["stay_id", "hour_from_intime"]).sum())
    add_check(
        "Temporal",
        "Zero duplicate (stay_id, hour_from_intime)",
        dup_pairs == 0,
        f"{len(df_cohort):,} rows checked; {dup_pairs} duplicate pairs",
    )

    # 7. Temporal Integrity: strictly monotonic increasing hour_from_intime per stay
    non_monotonic_stays = 0
    for _, grp in df_cohort.groupby("stay_id", sort=False):
        hrs = grp["hour_from_intime"].tolist()
        if not all(hrs[i] < hrs[i + 1] for i in range(len(hrs) - 1)):
            non_monotonic_stays += 1
    add_check(
        "Temporal",
        "Strictly monotonic hour_from_intime per stay",
        non_monotonic_stays == 0,
        f"{len(proc_stays)} stays checked; {non_monotonic_stays} non-monotonic stays",
    )

    # 8. Target Integrity: deterioration labels strictly in {0, 1}
    target_invalid = 0
    for tcol in ["instant_deterioration", "target_deterioration_lead"]:
        if tcol in df_cohort.columns:
            vals = df_cohort[tcol].dropna()
            bad = int((~vals.isin([0, 1])).sum())
            target_invalid += bad
            if df_cohort[tcol].isna().any():
                target_invalid += int(df_cohort[tcol].isna().sum())
    add_check(
        "Targets",
        "Valid binary deterioration labels (0/1)",
        target_invalid == 0,
        f"{target_invalid} invalid/NaN target entries",
    )

    # 9. Schema Integrity: validate_cohort_dataframe from src/data/schemas.py
    schema_ok, schema_rep = validate_cohort_dataframe(df_cohort, require_targets=True, strict_bounds=False)
    err_summary = "0 errors" if schema_ok else f"{len(schema_rep['errors'])} errors: {schema_rep['errors'][0]}"
    add_check(
        "Schema",
        "src/data/schemas.py validate_cohort_dataframe",
        schema_ok,
        f"{err_summary}; {len(schema_rep['warnings'])} bound warnings",
    )

    all_passed = all(c["passed"] for c in checks)
    return all_passed, checks


def format_verification_table(all_checks: List[Dict[str, Any]], overall_passed: bool) -> str:
    """
    Formats structured ASCII pass/fail verification tables for terminal display.
    """
    lines: List[str] = []
    sep = "=" * 104
    sub = "-" * 104

    lines.append(sep)
    lines.append("MIMIC-IV AUTOMATED COHORT CONSISTENCY & REFERENTIAL INTEGRITY VERIFICATION")
    lines.append(sep)
    lines.append(
        f"{'Cohort':<28} {'Category':<12} {'Check':<38} {'Status':<8} {'Details'}"
    )
    lines.append(sub)

    for row in all_checks:
        lines.append(
            f"{row['cohort']:<28} {row['category']:<12} {row['check']:<38} "
            f"[{row['status']:<4}]  {row['details']}"
        )

    lines.append(sub)
    passed_cnt = sum(1 for c in all_checks if c["passed"])
    lines.append(
        f"OVERALL INTEGRITY STATUS: {'PASS' if overall_passed else 'FAIL'} "
        f"({passed_cnt}/{len(all_checks)} checks passed)"
    )
    lines.append(sep)
    return "\n".join(lines)


def generate_markdown_report(
    all_checks: List[Dict[str, Any]],
    overall_passed: bool,
    output_path: Path,
    dataset_dir: Path,
) -> Path:
    """
    Saves the cohort integrity verification report as Markdown (zero emojis).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    passed_cnt = sum(1 for c in all_checks if c["passed"])
    lines: List[str] = [
        "# MIMIC-IV Cohort Integrity & Referential Verification Report",
        "",
        f"**Raw Reference Directory**: `{dataset_dir}`  ",
        f"**Overall Status**: **{'PASS' if overall_passed else 'FAIL'}** ({passed_cnt}/{len(all_checks)} checks passed)",
        "",
        "| Cohort File | Category | Integrity Check | Status | Details |",
        "| :--- | :--- | :--- | :---: | :--- |",
    ]

    for row in all_checks:
        lines.append(
            f"| `{row['cohort']}` | {row['category']} | {row['check']} | "
            f"**{row['status']}** | {row['details']} |"
        )

    lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_integrity_verification(
    dataset_dir: Optional[str] = None,
    processed_csv: Optional[str] = None,
    respiratory_csv: Optional[str] = None,
    output_md: Optional[str] = None,
) -> int:
    """
    Executes end-to-end cohort integrity verification across processed CSV(s)
    and raw MIMIC-IV tables. Returns 0 if all checks pass, 1 otherwise.
    """
    base_dir = Path(dataset_dir) if dataset_dir else REL_DATASET_DIR
    raw_tables = load_raw_reference_tables(base_dir)

    targets: List[Path] = []
    proc_path = Path(processed_csv) if processed_csv else DEFAULT_PROCESSED_COHORT
    if not proc_path.is_file():
        raise FileNotFoundError(f"Primary processed cohort CSV not found: {proc_path}")
    targets.append(proc_path)

    resp_path = Path(respiratory_csv) if respiratory_csv else DEFAULT_RESPIRATORY_COHORT
    if resp_path.is_file():
        targets.append(resp_path)

    all_checks: List[Dict[str, Any]] = []
    overall_passed = True

    for csv_path in targets:
        df_cohort = pd.read_csv(csv_path, low_memory=False)
        passed, checks = verify_cohort_against_raw(df_cohort, raw_tables, cohort_name=csv_path.name)
        all_checks.extend(checks)
        if not passed:
            overall_passed = False

    table_text = format_verification_table(all_checks, overall_passed)
    print("")
    print(table_text)
    print("")

    report_path = Path(output_md) if output_md else DEFAULT_OUTPUT_MD
    generate_markdown_report(all_checks, overall_passed, report_path, base_dir)
    print(f"Saved cohort integrity report to: {report_path}")

    return 0 if overall_passed else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify cohort consistency between raw MIMIC-IV tables and processed CSVs."
    )
    parser.add_argument("--dataset-dir", type=str, default=None, help="Raw MIMIC-IV dataset directory.")
    parser.add_argument("--input", type=str, default=None, help="Primary processed cohort CSV path.")
    parser.add_argument("--respiratory-csv", type=str, default=None, help="Optional respiratory cohort CSV path.")
    parser.add_argument("--output", type=str, default=None, help="Markdown report output path.")
    args = parser.parse_args()

    ret = run_integrity_verification(
        dataset_dir=args.dataset_dir,
        processed_csv=args.input,
        respiratory_csv=args.respiratory_csv,
        output_md=args.output,
    )
    sys.exit(ret)


if __name__ == "__main__":
    main()
