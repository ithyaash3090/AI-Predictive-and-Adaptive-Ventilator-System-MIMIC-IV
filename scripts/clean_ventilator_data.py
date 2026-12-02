"""
Flow-Sheet Ventilator Measurements Cleaning Utility.
Inspects raw ventilator flow-sheet item IDs from MIMIC-IV icu/chartevents,
normalizes mixed unit entries (e.g., FiO2 fraction vs percentage, Minute Volume scale),
resolves duplicate/paired charted settings (PEEP set/total, Tidal Volume set/obs),
enforces lung-mechanics consistency assertions (PIP >= Pplat >= PEEP, Driving Pressure),
and outputs structured terminal and Markdown cleaning reports.

Assigned for Week 2 Task 2.7 (Issue #53) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Default relative paths
REL_DATASET_DIR = Path("mimic-iv-demo-dataset") / "mimic-iv-clinical-database-demo-2.2"
REL_CHARTEVENTS = "icu/chartevents.csv.gz"
DEFAULT_OUTPUT_MD = Path("outputs") / "ventilator_cleaning_report.md"

# Ventilator flow-sheet Item IDs in MIMIC-IV chartevents
VENTILATOR_ITEMS: Dict[int, Dict[str, Any]] = {
    223835: {"key": "fio2", "name": "FiO2", "unit": "%", "range": (21.0, 100.0)},
    220339: {"key": "peep_set", "name": "PEEP Set", "unit": "cmH2O", "range": (0.0, 30.0)},
    224700: {"key": "peep_total", "name": "Total PEEP Level", "unit": "cmH2O", "range": (0.0, 30.0)},
    224684: {"key": "tidal_volume_set", "name": "Tidal Volume (Set)", "unit": "mL", "range": (100.0, 1500.0)},
    224685: {"key": "tidal_volume_obs", "name": "Tidal Volume (Observed)", "unit": "mL", "range": (100.0, 1500.0)},
    224695: {"key": "peak_insp_pressure", "name": "Peak Inspiratory Pressure", "unit": "cmH2O", "range": (5.0, 80.0)},
    224696: {"key": "plateau_pressure", "name": "Plateau Pressure", "unit": "cmH2O", "range": (5.0, 60.0)},
    224687: {"key": "minute_volume", "name": "Minute Volume", "unit": "L/min", "range": (0.5, 40.0)},
}


def resolve_table_path(base_dir: Path, rel_table_path: str) -> Optional[Path]:
    """
    Resolves table file path across standard MIMIC-IV distribution layouts:
    - Direct compressed: base_dir / rel_table_path (e.g. icu/chartevents.csv.gz)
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


def normalize_fio2_value(val: float) -> Tuple[float, str]:
    """
    Normalizes FiO2 measurements into percentage [21.0, 100.0].
    - Values in [0.21, 1.0] are treated as fractional FiO2 and scaled by 100.
    - Values in [21.0, 100.0] are kept as valid percentages.
    - All other values (e.g. 0.0, 4.0, >100.0) are quarantined as NaN.
    Returns (normalized_value, status_flag).
    """
    if pd.isna(val):
        return np.nan, "missing"
    if 0.21 <= val <= 1.0:
        return float(val * 100.0), "normalized_fraction"
    if 21.0 <= val <= 100.0:
        return float(val), "valid"
    return np.nan, "quarantined_out_of_range"


def normalize_minute_volume_value(val: float) -> Tuple[float, str]:
    """
    Normalizes Minute Volume measurements into L/min [0.5, 40.0].
    - Values in [0.5, 40.0] are kept as valid L/min.
    - Values in [500.0, 40000.0] are treated as mL/min and divided by 1000.0.
    - All other values (e.g. 0.0, 608.0? Wait: 500-40000 could be mL/min;
      values > 40 and < 500 or > 40000 or < 0.5) are quarantined.
    Returns (normalized_value, status_flag).
    """
    if pd.isna(val):
        return np.nan, "missing"
    if 0.5 <= val <= 40.0:
        return float(val), "valid"
    if 1000.0 <= val <= 40000.0:
        return float(val / 1000.0), "normalized_ml_to_l"
    return np.nan, "quarantined_out_of_range"


def normalize_ventilator_units(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Applies unit normalization and physiological plausibility checks to raw
    ventilator flow-sheet chartevents rows.
    Expects columns: ['stay_id', 'charttime', 'itemid', 'valuenum'].
    """
    df = df_raw[df_raw["itemid"].isin(VENTILATOR_ITEMS.keys())].copy()
    df["valuenum"] = pd.to_numeric(df["valuenum"], errors="coerce")
    df = df.dropna(subset=["valuenum"]).copy()

    cleaned_values = np.empty(len(df), dtype=float)
    statuses: List[str] = []

    itemids = df["itemid"].to_numpy()
    vals = df["valuenum"].to_numpy()

    for idx in range(len(df)):
        iid = int(itemids[idx])
        v = float(vals[idx])
        if iid == 223835:
            norm_v, status = normalize_fio2_value(v)
        elif iid == 224687:
            norm_v, status = normalize_minute_volume_value(v)
        else:
            low, high = VENTILATOR_ITEMS[iid]["range"]
            if low <= v <= high:
                norm_v, status = v, "valid"
            else:
                norm_v, status = np.nan, "quarantined_out_of_range"

        cleaned_values[idx] = norm_v
        statuses.append(status)

    df["clean_value"] = cleaned_values
    df["clean_status"] = statuses
    df["param_key"] = df["itemid"].map(lambda k: VENTILATOR_ITEMS[int(k)]["key"])

    # Per-parameter audit metrics
    item_summary: List[Dict[str, Any]] = []
    total_raw = len(df)
    total_normalized = 0
    total_quarantined = 0

    for iid, meta in VENTILATOR_ITEMS.items():
        sub = df[df["itemid"] == iid]
        raw_cnt = len(sub)
        norm_cnt = int(sub["clean_status"].isin(["normalized_fraction", "normalized_ml_to_l"]).sum())
        quar_cnt = int((sub["clean_status"] == "quarantined_out_of_range").sum())
        valid_after = int(sub["clean_value"].notna().sum())

        total_normalized += norm_cnt
        total_quarantined += quar_cnt

        item_summary.append({
            "itemid": iid,
            "key": meta["key"],
            "name": meta["name"],
            "unit": meta["unit"],
            "raw_count": raw_cnt,
            "normalized_count": norm_cnt,
            "quarantined_count": quar_cnt,
            "valid_after": valid_after,
        })

    stats = {
        "total_raw_rows": total_raw,
        "total_units_normalized": total_normalized,
        "total_unit_quarantined": total_quarantined,
        "total_valid_after_unit_cleaning": int(df["clean_value"].notna().sum()),
        "item_summary": item_summary,
    }

    return df, stats


def resolve_duplicate_charted_settings(
    df_norm: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Resolves duplicate charted ventilator readings within the same (stay_id, hour)
    and reconciles paired settings:
    - peep: prefers peep_total (224700) over peep_set (220339); flags conflict if |diff| > 5 cmH2O.
    - tidal_volume: prefers tidal_volume_obs (224685) over tidal_volume_set (224684);
      flags conflict if |diff| > 150 mL.
    """
    valid_df = df_norm.dropna(subset=["clean_value"]).copy()
    valid_df["charttime_dt"] = pd.to_datetime(valid_df["charttime"], errors="coerce")
    valid_df = valid_df.dropna(subset=["charttime_dt"]).copy()
    valid_df["hour"] = valid_df["charttime_dt"].dt.floor("h")

    exact_dups = int(
        valid_df.duplicated(subset=["stay_id", "charttime_dt", "itemid"], keep=False).sum()
    )
    hourly_multi_obs = int(
        valid_df.duplicated(subset=["stay_id", "hour", "itemid"], keep="first").sum()
    )

    # Pivot to hourly median per (stay_id, hour)
    hourly_df = valid_df.pivot_table(
        index=["stay_id", "hour"],
        columns="param_key",
        values="clean_value",
        aggfunc="median",
    ).reset_index()

    # Ensure all expected parameter columns exist
    for meta in VENTILATOR_ITEMS.values():
        col = meta["key"]
        if col not in hourly_df.columns:
            hourly_df[col] = np.nan

    # Reconcile PEEP (total vs set)
    peep_both = hourly_df["peep_total"].notna() & hourly_df["peep_set"].notna()
    peep_conflicts = int((peep_both & ((hourly_df["peep_total"] - hourly_df["peep_set"]).abs() > 5.0)).sum())
    hourly_df["peep"] = hourly_df["peep_total"].combine_first(hourly_df["peep_set"])

    # Reconcile Tidal Volume (obs vs set)
    vt_both = hourly_df["tidal_volume_obs"].notna() & hourly_df["tidal_volume_set"].notna()
    vt_conflicts = int((vt_both & ((hourly_df["tidal_volume_obs"] - hourly_df["tidal_volume_set"]).abs() > 150.0)).sum())
    hourly_df["tidal_volume"] = hourly_df["tidal_volume_obs"].combine_first(hourly_df["tidal_volume_set"])

    dup_stats = {
        "hourly_records": len(hourly_df),
        "exact_timestamp_duplicates": exact_dups,
        "intra_hour_duplicate_readings_resolved": hourly_multi_obs,
        "peep_paired_records": int(peep_both.sum()),
        "peep_conflicts_flagged": peep_conflicts,
        "tidal_volume_paired_records": int(vt_both.sum()),
        "tidal_volume_conflicts_flagged": vt_conflicts,
        "total_setting_conflicts": peep_conflicts + vt_conflicts,
    }

    return hourly_df, dup_stats


def enforce_mechanical_consistency(
    hourly_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Enforces lung-mechanics consistency assertions on hourly ventilator records:
    1. Peak Inspiratory Pressure (PIP) >= Plateau Pressure (Pplat)
    2. Plateau Pressure (Pplat) >= PEEP
    3. Peak Inspiratory Pressure (PIP) >= PEEP
    4. Driving Pressure (DP = Pplat - PEEP) must be > 0 and <= 50 cmH2O
    Quarantines invalid mechanics fields to NaN and records violation counts.
    """
    df = hourly_df.copy()

    pip_lt_pplat_mask = (
        df["peak_insp_pressure"].notna()
        & df["plateau_pressure"].notna()
        & (df["peak_insp_pressure"] < df["plateau_pressure"])
    )
    pplat_lt_peep_mask = (
        df["plateau_pressure"].notna()
        & df["peep"].notna()
        & (df["plateau_pressure"] < df["peep"])
    )
    pip_lt_peep_mask = (
        df["peak_insp_pressure"].notna()
        & df["peep"].notna()
        & (df["peak_insp_pressure"] < df["peep"])
    )

    # Raw driving pressure before mechanics quarantine
    raw_dp = df["plateau_pressure"] - df["peep"]
    invalid_dp_mask = (
        df["plateau_pressure"].notna()
        & df["peep"].notna()
        & ((raw_dp <= 0.0) | (raw_dp > 50.0))
    )

    any_mechanics_violation = (
        pip_lt_pplat_mask | pplat_lt_peep_mask | pip_lt_peep_mask | invalid_dp_mask
    )

    # Quarantine violating pressure records
    df.loc[pip_lt_pplat_mask | pip_lt_peep_mask, "peak_insp_pressure"] = np.nan
    df.loc[pplat_lt_peep_mask | invalid_dp_mask, "plateau_pressure"] = np.nan

    # Compute validated Driving Pressure after quarantine
    df["driving_pressure"] = df["plateau_pressure"] - df["peep"]
    df.loc[
        df["driving_pressure"].notna()
        & ((df["driving_pressure"] <= 0.0) | (df["driving_pressure"] > 50.0)),
        "driving_pressure",
    ] = np.nan

    mech_stats = {
        "records_before_mechanics_check": len(df),
        "pip_lt_pplat_violations": int(pip_lt_pplat_mask.sum()),
        "pplat_lt_peep_violations": int(pplat_lt_peep_mask.sum()),
        "pip_lt_peep_violations": int(pip_lt_peep_mask.sum()),
        "invalid_driving_pressure_records": int(invalid_dp_mask.sum()),
        "total_invalid_mechanics_quarantined": int(any_mechanics_violation.sum()),
        "valid_driving_pressure_after": int(df["driving_pressure"].notna().sum()),
    }

    return df, mech_stats


def format_cleaning_summary(
    unit_stats: Dict[str, Any],
    dup_stats: Dict[str, Any],
    mech_stats: Dict[str, Any],
) -> str:
    """
    Formats structured ASCII cleaning summary tables for terminal output.
    """
    lines: List[str] = []
    sep = "=" * 88
    sub = "-" * 88

    lines.append(sep)
    lines.append("MIMIC-IV FLOW-SHEET VENTILATOR MEASUREMENTS CLEANING SUMMARY")
    lines.append(sep)
    lines.append("")
    lines.append("1. Unit Normalization & Range Quarantine (Per Flow-Sheet Item):")
    lines.append(sub)
    lines.append(
        f"{'ItemID':<8} {'Parameter':<26} {'Raw Rows':<10} {'Normalized':<12} {'Quarantined':<12} {'Valid After':<12}"
    )
    lines.append(sub)

    for row in unit_stats["item_summary"]:
        lines.append(
            f"{row['itemid']:<8} {row['name']:<26} {row['raw_count']:<10,} "
            f"{row['normalized_count']:<12,} {row['quarantined_count']:<12,} {row['valid_after']:<12,}"
        )

    lines.append(sub)
    lines.append(
        f"{'TOTAL':<35} {unit_stats['total_raw_rows']:<10,} "
        f"{unit_stats['total_units_normalized']:<12,} "
        f"{unit_stats['total_unit_quarantined']:<12,} "
        f"{unit_stats['total_valid_after_unit_cleaning']:<12,}"
    )
    lines.append("")
    lines.append("2. Duplicate Resolution & Paired Setting Reconciliation (Hourly Grid):")
    lines.append(sub)
    lines.append(f"  Hourly Ventilator Grid Rows:            {dup_stats['hourly_records']:,}")
    lines.append(f"  Exact Timestamp Duplicates:             {dup_stats['exact_timestamp_duplicates']:,}")
    lines.append(f"  Intra-Hour Duplicate Readings Merged:   {dup_stats['intra_hour_duplicate_readings_resolved']:,}")
    lines.append(f"  PEEP Conflicts Flagged (|tot-set|>5):   {dup_stats['peep_conflicts_flagged']:,} / {dup_stats['peep_paired_records']:,}")
    lines.append(f"  Tidal Vol Conflicts Flagged (>150 mL):  {dup_stats['tidal_volume_conflicts_flagged']:,} / {dup_stats['tidal_volume_paired_records']:,}")
    lines.append("")
    lines.append("3. Lung-Mechanics Consistency Assertions (PIP >= Pplat >= PEEP, DP > 0):")
    lines.append(sub)
    lines.append(f"  PIP < Pplat Violations Quarantined:     {mech_stats['pip_lt_pplat_violations']:,}")
    lines.append(f"  Pplat < PEEP Violations Quarantined:    {mech_stats['pplat_lt_peep_violations']:,}")
    lines.append(f"  PIP < PEEP Violations Quarantined:      {mech_stats['pip_lt_peep_violations']:,}")
    lines.append(f"  Invalid Driving Pressure (<=0 or >50):  {mech_stats['invalid_driving_pressure_records']:,}")
    lines.append(f"  Total Records w/ Mechanics Quarantine:  {mech_stats['total_invalid_mechanics_quarantined']:,}")
    lines.append(f"  Valid Driving Pressure Records After:   {mech_stats['valid_driving_pressure_after']:,}")
    lines.append(sep)

    return "\n".join(lines)


def generate_markdown_report(
    unit_stats: Dict[str, Any],
    dup_stats: Dict[str, Any],
    mech_stats: Dict[str, Any],
    output_path: Path,
    source_path: Path,
) -> Path:
    """
    Generates a structured Markdown report of ventilator cleaning results.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# MIMIC-IV Ventilator Flow-Sheet Data Cleaning Report",
        "",
        f"**Source Telemetry**: `{source_path}`",
        "",
        "## 1. Unit Normalization & Physiological Range Quarantine",
        "",
        "| Item ID | Parameter | Unit | Raw Rows | Units Normalized | Out-of-Range Quarantined | Valid After Cleaning |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]

    for row in unit_stats["item_summary"]:
        lines.append(
            f"| {row['itemid']} | {row['name']} | {row['unit']} | "
            f"{row['raw_count']:,} | {row['normalized_count']:,} | "
            f"{row['quarantined_count']:,} | {row['valid_after']:,} |"
        )

    lines.extend([
        f"| **TOTAL** | **All Ventilator Items** | - | "
        f"**{unit_stats['total_raw_rows']:,}** | **{unit_stats['total_units_normalized']:,}** | "
        f"**{unit_stats['total_unit_quarantined']:,}** | **{unit_stats['total_valid_after_unit_cleaning']:,}** |",
        "",
        "## 2. Duplicate Charted Settings & Reconciliation",
        "",
        "| Metric | Count |",
        "| :--- | ---: |",
        f"| Hourly Ventilator Grid Rows | {dup_stats['hourly_records']:,} |",
        f"| Exact Timestamp Duplicates | {dup_stats['exact_timestamp_duplicates']:,} |",
        f"| Intra-Hour Duplicate Readings Merged (Median) | {dup_stats['intra_hour_duplicate_readings_resolved']:,} |",
        f"| PEEP Paired Records (Total vs Set) | {dup_stats['peep_paired_records']:,} |",
        f"| PEEP Conflicts Flagged (|Total - Set| > 5 cmH2O) | {dup_stats['peep_conflicts_flagged']:,} |",
        f"| Tidal Volume Paired Records (Obs vs Set) | {dup_stats['tidal_volume_paired_records']:,} |",
        f"| Tidal Volume Conflicts Flagged (|Obs - Set| > 150 mL) | {dup_stats['tidal_volume_conflicts_flagged']:,} |",
        "",
        "## 3. Lung-Mechanics Consistency Assertions",
        "",
        "Enforces `Peak Inspiratory Pressure >= Plateau Pressure >= PEEP` and valid `Driving Pressure = Pplat - PEEP` (`0 < DP <= 50 cmH2O`).",
        "",
        "| Consistency Check | Quarantined Records |",
        "| :--- | ---: |",
        f"| PIP < Plateau Pressure | {mech_stats['pip_lt_pplat_violations']:,} |",
        f"| Plateau Pressure < PEEP | {mech_stats['pplat_lt_peep_violations']:,} |",
        f"| PIP < PEEP | {mech_stats['pip_lt_peep_violations']:,} |",
        f"| Invalid Driving Pressure (<= 0 or > 50 cmH2O) | {mech_stats['invalid_driving_pressure_records']:,} |",
        f"| **Total Hourly Rows Impacted by Mechanics Quarantine** | **{mech_stats['total_invalid_mechanics_quarantined']:,}** |",
        f"| **Valid Driving Pressure Measurements After Cleaning** | **{mech_stats['valid_driving_pressure_after']:,}** |",
        "",
    ])

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_cleaning_pipeline(
    dataset_dir: Optional[str] = None,
    output_md: Optional[str] = None,
) -> int:
    """
    Executes the full ventilator flow-sheet cleaning pipeline and returns exit code 0.
    """
    base_dir = Path(dataset_dir) if dataset_dir else REL_DATASET_DIR
    chartevents_path = resolve_table_path(base_dir, REL_CHARTEVENTS)
    if chartevents_path is None:
        raise FileNotFoundError(
            f"Could not locate {REL_CHARTEVENTS} under {base_dir}"
        )

    print(f"Inspecting ventilator flow-sheet measurements from: {chartevents_path}")
    df_raw = pd.read_csv(
        chartevents_path,
        usecols=["stay_id", "charttime", "itemid", "valuenum"],
        low_memory=False,
    )

    df_norm, unit_stats = normalize_ventilator_units(df_raw)
    hourly_df, dup_stats = resolve_duplicate_charted_settings(df_norm)
    _, mech_stats = enforce_mechanical_consistency(hourly_df)

    summary_text = format_cleaning_summary(unit_stats, dup_stats, mech_stats)
    print("")
    print(summary_text)
    print("")

    report_path = Path(output_md) if output_md else DEFAULT_OUTPUT_MD
    generate_markdown_report(unit_stats, dup_stats, mech_stats, report_path, chartevents_path)
    print(f"Saved ventilator cleaning report to: {report_path}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean and validate MIMIC-IV ventilator flow-sheet measurements."
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=None,
        help="Path to MIMIC-IV dataset root directory.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save Markdown cleaning report (default: outputs/ventilator_cleaning_report.md).",
    )
    args = parser.parse_args()
    ret = run_cleaning_pipeline(dataset_dir=args.dataset_dir, output_md=args.output)
    sys.exit(ret)


if __name__ == "__main__":
    main()
