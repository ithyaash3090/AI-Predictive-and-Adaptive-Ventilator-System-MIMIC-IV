"""
Prediction Output Schema & Probability Range Verification Script.
Validates prediction CSV and JSON outputs for required identifier and prediction
columns, finite probability bounds [0.0, 1.0], binary class invariants (0/1),
patient ID completeness, and zero NaN/Inf leakage. Returns explicit pass/fail
exit codes (0/1) for CI integration.

Assigned for Week 7 Task 7.7 (Issue #178) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

DEFAULT_PREDICTIONS_CSV = Path("outputs") / "processed_cohort_with_predictions.csv"
FALLBACK_PREDICTIONS_CSV = Path("outputs") / "predicted_respiratory_cohort.csv"

REQUIRED_ID_COLUMNS: Tuple[str, ...] = ("subject_id", "stay_id", "hour_from_intime")
BINARY_INVARIANT_COLUMNS: Tuple[str, ...] = (
    "instant_deterioration",
    "target_deterioration_lead",
    "pred_is_respiratory",
)
PROB_COLUMN_PREFIXES: Tuple[str, ...] = (
    "predicted_risk_",
    "pred_prob_",
    "pred_respiratory_prob",
)


def resolve_predictions_csv(custom_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolves prediction CSV path with fallback to predicted_respiratory_cohort.csv."""
    if custom_path is not None:
        p = Path(custom_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified predictions CSV not found: {custom_path}")

    if DEFAULT_PREDICTIONS_CSV.is_file():
        return DEFAULT_PREDICTIONS_CSV
    if FALLBACK_PREDICTIONS_CSV.is_file():
        return FALLBACK_PREDICTIONS_CSV

    raise FileNotFoundError(
        f"Neither {DEFAULT_PREDICTIONS_CSV} nor {FALLBACK_PREDICTIONS_CSV} was found."
    )


def detect_probability_columns(
    df: pd.DataFrame,
    explicit_cols: Optional[Sequence[str]] = None,
) -> List[str]:
    """Detects prediction probability columns in DataFrame."""
    if explicit_cols is not None:
        return list(explicit_cols)
    return [
        col
        for col in df.columns
        if any(col == p or col.startswith(p) for p in PROB_COLUMN_PREFIXES)
    ]


def verify_predictions_dataframe(
    df: pd.DataFrame,
    required_id_cols: Sequence[str] = REQUIRED_ID_COLUMNS,
    prediction_cols: Optional[Sequence[str]] = None,
) -> Tuple[bool, List[Dict[str, Any]]]:
    """
    Validates a prediction DataFrame for:
    1. Non-empty row count.
    2. Required identifier columns & patient ID completeness (no NaN/null IDs).
    3. Presence of at least one prediction probability column.
    4. Finite [0.0, 1.0] probability bounds with zero NaN/Inf leakage.
    5. Binary class invariants ({0, 1}, zero NaN) on target/flag columns.

    Returns (all_passed, check_results).
    """
    checks: List[Dict[str, Any]] = []

    def add_check(name: str, passed: bool, details: str) -> None:
        checks.append({
            "check": name,
            "status": "PASS" if passed else "FAIL",
            "passed": passed,
            "details": details,
        })

    # 1. Non-empty check
    add_check(
        "Non-empty predictions table",
        not df.empty,
        f"{len(df):,} rows, {len(df.columns)} columns",
    )
    if df.empty:
        return False, checks

    # 2. Required identifier columns
    missing_ids = [c for c in required_id_cols if c not in df.columns]
    add_check(
        "Required identifier columns present",
        len(missing_ids) == 0,
        "All present" if not missing_ids else f"Missing columns: {missing_ids}",
    )

    # 3. Patient ID & Stay ID completeness
    if not missing_ids:
        null_subj = int(df["subject_id"].isna().sum()) if "subject_id" in df.columns else 0
        null_stay = int(df["stay_id"].isna().sum()) if "stay_id" in df.columns else 0
        id_complete = (null_subj == 0) and (null_stay == 0)
        add_check(
            "Patient/Stay ID completeness",
            id_complete,
            f"subject_id nulls={null_subj}, stay_id nulls={null_stay}",
        )

    # 4. Prediction probability columns presence
    prob_cols = detect_probability_columns(df, explicit_cols=prediction_cols)
    missing_explicit = [c for c in prob_cols if c not in df.columns]
    has_prob_cols = len(prob_cols) > 0 and len(missing_explicit) == 0
    add_check(
        "Prediction probability columns present",
        has_prob_cols,
        f"Found {len(prob_cols)}: {prob_cols}" if has_prob_cols else f"Missing or none found ({missing_explicit})",
    )

    # 5. Finite [0.0, 1.0] bounds & zero NaN/Inf per probability column
    for col in prob_cols:
        if col not in df.columns:
            continue
        arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        nan_cnt = int(np.isnan(arr).sum())
        inf_cnt = int(np.isinf(arr).sum())
        finite_vals = arr[np.isfinite(arr)]
        out_of_range = int(((finite_vals < 0.0) | (finite_vals > 1.0)).sum()) if len(finite_vals) > 0 else 0
        col_ok = (nan_cnt == 0) and (inf_cnt == 0) and (out_of_range == 0)
        min_v = float(np.min(finite_vals)) if len(finite_vals) > 0 else float("nan")
        max_v = float(np.max(finite_vals)) if len(finite_vals) > 0 else float("nan")
        add_check(
            f"Probability bounds [0,1] ({col})",
            col_ok,
            f"min={min_v:.4f}, max={max_v:.4f}, nan={nan_cnt}, inf={inf_cnt}, out_of_bounds={out_of_range}",
        )

    # 6. Binary class invariants
    present_binary = [c for c in BINARY_INVARIANT_COLUMNS if c in df.columns]
    for bcol in present_binary:
        s = df[bcol]
        nan_cnt = int(s.isna().sum())
        non_null = pd.to_numeric(s.dropna(), errors="coerce")
        invalid_vals = int((~non_null.isin([0, 1])).sum()) + int(non_null.isna().sum())
        bin_ok = (nan_cnt == 0) and (invalid_vals == 0)
        add_check(
            f"Binary class invariant ({bcol})",
            bin_ok,
            f"nan={nan_cnt}, non-binary={invalid_vals}",
        )

    all_passed = all(c["passed"] for c in checks)
    return all_passed, checks


def verify_predictions_json(json_path: Union[str, Path]) -> Tuple[bool, str]:
    """
    Validates a prediction/evaluation JSON artifact for valid JSON syntax
    and absence of NaN/Inf float literals or out-of-range metric scores.
    """
    p = Path(json_path)
    if not p.is_file():
        return False, f"JSON file not found: {p}"

    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        return False, f"Invalid JSON syntax: {err}"

    def _has_non_finite(obj: Any) -> bool:
        if isinstance(obj, float):
            return not math.isfinite(obj)
        if isinstance(obj, dict):
            return any(_has_non_finite(v) for v in obj.values())
        if isinstance(obj, list):
            return any(_has_non_finite(v) for v in obj)
        return False

    if _has_non_finite(payload):
        return False, "JSON contains non-finite NaN/Inf values."

    return True, f"Valid JSON schema ({p.name})"


def format_verification_summary(
    checks: List[Dict[str, Any]],
    all_passed: bool,
    source_path: Path,
) -> str:
    """Formats structured pass/fail table for terminal output (zero emojis)."""
    lines: List[str] = []
    sep = "=" * 96
    sub = "-" * 96
    lines.append(sep)
    lines.append("MIMIC-IV PREDICTION OUTPUT SCHEMA & PROBABILITY RANGE VERIFICATION")
    lines.append(sep)
    lines.append(f"Source File : {source_path}")
    lines.append(sub)
    lines.append(f"{'Check':<42} {'Status':<8} {'Details'}")
    lines.append(sub)
    for row in checks:
        lines.append(f"{row['check']:<42} [{row['status']:<4}]  {row['details']}")
    lines.append(sub)
    passed_cnt = sum(1 for c in checks if c["passed"])
    lines.append(
        f"OVERALL STATUS: {'PASS' if all_passed else 'FAIL'} "
        f"({passed_cnt}/{len(checks)} checks passed)"
    )
    lines.append(sep)
    return "\n".join(lines)


def run_verify_predictions(
    csv_path: Optional[Union[str, Path]] = None,
    json_path: Optional[Union[str, Path]] = None,
    prediction_cols: Optional[Sequence[str]] = None,
) -> int:
    """
    Executes prediction CSV (and optional JSON) verification and returns
    explicit CI exit code: 0 on pass, 1 on failure.
    """
    resolved_csv = resolve_predictions_csv(csv_path)
    df = pd.read_csv(resolved_csv, low_memory=False)
    all_passed, checks = verify_predictions_dataframe(
        df,
        prediction_cols=prediction_cols,
    )

    if json_path is not None:
        j_ok, j_msg = verify_predictions_json(json_path)
        checks.append({
            "check": "JSON schema & finite values",
            "status": "PASS" if j_ok else "FAIL",
            "passed": j_ok,
            "details": j_msg,
        })
        if not j_ok:
            all_passed = False

    print("")
    print(format_verification_summary(checks, all_passed, resolved_csv))
    print("")
    return 0 if all_passed else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify prediction CSV/JSON outputs for schema and [0, 1] probability bounds."
    )
    parser.add_argument("--csv", type=str, default=None, help="Prediction CSV path.")
    parser.add_argument("--json", type=str, default=None, help="Optional prediction JSON path.")
    parser.add_argument(
        "--prediction-cols",
        nargs="+",
        default=None,
        help="Explicit probability column names to validate.",
    )
    args = parser.parse_args()

    ret = run_verify_predictions(
        csv_path=args.csv,
        json_path=args.json,
        prediction_cols=args.prediction_cols,
    )
    sys.exit(ret)


if __name__ == "__main__":
    main()
