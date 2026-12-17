"""
Closed-loop physiological respiratory simulation runner with structured JSON
and CSV telemetry export utilities and schema validation.

Assigned for Week 9 Task 9.7 (Issue #227) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.simulator import RespiratorySimulator

DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "outputs" / "simulation_results.json"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "outputs" / "simulation_telemetry.csv"

REQUIRED_TOP_LEVEL_KEYS: Tuple[str, ...] = (
    "scenario",
    "total_steps",
    "summary",
    "fixed_history",
    "adaptive_history",
)
REQUIRED_STRATEGY_KEYS: Tuple[str, ...] = ("fixed_strategy", "adaptive_strategy")
REQUIRED_SUMMARY_KEYS: Tuple[str, ...] = (
    "min_spo2",
    "mean_spo2",
    "max_driving_pressure",
    "mean_driving_pressure",
    "max_plateau_pressure",
    "hours_in_hypoxemia",
    "hours_in_high_driving_pressure",
)
REQUIRED_SETTINGS_KEYS: Tuple[str, ...] = (
    "fio2",
    "peep",
    "tidal_volume_ml",
    "respiratory_rate",
)
REQUIRED_VITALS_KEYS: Tuple[str, ...] = (
    "plateau_pressure",
    "driving_pressure",
    "peak_insp_pressure",
    "effective_compliance",
    "minute_ventilation",
    "paco2",
    "ph",
    "pao2",
    "spo2",
    "effective_shunt",
    "sf_ratio",
    "pf_ratio",
    "rox_index",
    "vt_per_kg_pbw",
)

CSV_TELEMETRY_COLUMNS: Tuple[str, ...] = (
    "scenario",
    "total_steps",
    "strategy",
    "step",
    "hour",
    "fio2",
    "peep",
    "tidal_volume_ml",
    "respiratory_rate",
    "plateau_pressure",
    "driving_pressure",
    "peak_insp_pressure",
    "effective_compliance",
    "minute_ventilation",
    "paco2",
    "ph",
    "pao2",
    "spo2",
    "effective_shunt",
    "sf_ratio",
    "pf_ratio",
    "rox_index",
    "vt_per_kg_pbw",
    "predicted_risk",
    "lung_injury_alert",
    "urgency_level",
    "requires_clinician_approval",
    "strategy_min_spo2",
    "strategy_mean_spo2",
    "strategy_max_driving_pressure",
    "strategy_mean_driving_pressure",
    "strategy_max_plateau_pressure",
    "strategy_hours_in_hypoxemia",
    "strategy_hours_in_high_driving_pressure",
)

_CSV_NUMERIC_COLUMNS: Tuple[str, ...] = (
    "total_steps",
    "step",
    "hour",
    "fio2",
    "peep",
    "tidal_volume_ml",
    "respiratory_rate",
    "plateau_pressure",
    "driving_pressure",
    "peak_insp_pressure",
    "effective_compliance",
    "minute_ventilation",
    "paco2",
    "ph",
    "pao2",
    "spo2",
    "effective_shunt",
    "sf_ratio",
    "pf_ratio",
    "rox_index",
    "vt_per_kg_pbw",
    "predicted_risk",
    "strategy_min_spo2",
    "strategy_mean_spo2",
    "strategy_max_driving_pressure",
    "strategy_mean_driving_pressure",
    "strategy_max_plateau_pressure",
    "strategy_hours_in_hypoxemia",
    "strategy_hours_in_high_driving_pressure",
)


def _resolve_output_path(output_path: Union[str, Path]) -> Path:
    """Resolve an export file path, rejecting empty or invalid path inputs."""
    if not isinstance(output_path, (str, Path)) or not str(output_path).strip():
        raise ValueError(f"Output path must be a non-empty string or Path, got {output_path!r}.")
    resolved = Path(output_path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return resolved


def _require_finite_number(field_name: str, value: Any) -> float:
    """Validate that value is a finite real number (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Field '{field_name}' must be numeric, got {value!r}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"Field '{field_name}' must be finite, got {value!r}.")
    return numeric


def _to_json_compatible(obj: Any) -> Any:
    """Recursively convert dataclasses and nested structures into plain JSON types."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_json_compatible(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_json_compatible(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_compatible(item) for item in obj]
    if hasattr(obj, "item") and callable(obj.item):
        return obj.item()
    return obj


def _validate_history_records(
    records: Any,
    history_key: str,
    expected_steps: int,
) -> None:
    """Validate an hourly strategy trajectory list against schema constraints."""
    if not isinstance(records, list) or len(records) != expected_steps:
        raise ValueError(
            f"'{history_key}' must contain exactly {expected_steps} step records, "
            f"got {len(records) if isinstance(records, list) else type(records).__name__}."
        )

    for idx, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Record {idx} in '{history_key}' must be a dict.")
        for key in ("step", "hour", "settings", "vitals", "predicted_risk", "lung_injury_alert"):
            if key not in record:
                raise ValueError(f"Missing '{key}' in '{history_key}[{idx}]'.")

        _require_finite_number(f"{history_key}[{idx}].step", record["step"])
        _require_finite_number(f"{history_key}[{idx}].hour", record["hour"])
        risk = _require_finite_number(f"{history_key}[{idx}].predicted_risk", record["predicted_risk"])
        if not (0.0 <= risk <= 1.0):
            raise ValueError(f"'{history_key}[{idx}].predicted_risk' out of [0, 1]: {risk}.")
        if not isinstance(record["lung_injury_alert"], bool):
            raise ValueError(f"'{history_key}[{idx}].lung_injury_alert' must be a bool.")

        settings = record["settings"]
        if not isinstance(settings, dict):
            raise ValueError(f"'{history_key}[{idx}].settings' must be a dict.")
        for s_key in REQUIRED_SETTINGS_KEYS:
            if s_key not in settings:
                raise ValueError(f"Missing setting '{s_key}' in '{history_key}[{idx}]'.")
            _require_finite_number(f"{history_key}[{idx}].settings.{s_key}", settings[s_key])

        vitals = record["vitals"]
        if not isinstance(vitals, dict):
            raise ValueError(f"'{history_key}[{idx}].vitals' must be a dict.")
        for v_key in REQUIRED_VITALS_KEYS:
            if v_key not in vitals:
                raise ValueError(f"Missing vital '{v_key}' in '{history_key}[{idx}]'.")
            _require_finite_number(f"{history_key}[{idx}].vitals.{v_key}", vitals[v_key])


def validate_simulation_results(results: Any) -> Dict[str, Any]:
    """
    Validate simulation payload structure, strategy summaries, and hourly
    trajectories, returning a JSON-serializable normalized copy.
    """
    normalized = _to_json_compatible(results)
    if not isinstance(normalized, dict):
        raise ValueError("Simulation results payload must be a dictionary.")

    missing_top = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in normalized]
    if missing_top:
        raise ValueError(f"Simulation results missing required keys: {missing_top}.")

    if not isinstance(normalized["scenario"], str) or not normalized["scenario"].strip():
        raise ValueError("Simulation 'scenario' must be a non-empty string.")

    total_steps = normalized["total_steps"]
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps <= 0:
        raise ValueError(f"Simulation 'total_steps' must be a positive integer, got {total_steps!r}.")

    summary = normalized["summary"]
    if not isinstance(summary, dict):
        raise ValueError("Simulation 'summary' must be a dictionary.")
    for strat_key in REQUIRED_STRATEGY_KEYS:
        if strat_key not in summary or not isinstance(summary[strat_key], dict):
            raise ValueError(f"Simulation 'summary' missing dictionary '{strat_key}'.")
        for metric_key in REQUIRED_SUMMARY_KEYS:
            if metric_key not in summary[strat_key]:
                raise ValueError(f"Missing metric '{metric_key}' in 'summary.{strat_key}'.")
            _require_finite_number(f"summary.{strat_key}.{metric_key}", summary[strat_key][metric_key])

    _validate_history_records(normalized["fixed_history"], "fixed_history", total_steps)
    _validate_history_records(normalized["adaptive_history"], "adaptive_history", total_steps)
    return normalized


def build_telemetry_csv_rows(results: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Flatten validated Fixed vs AI Adaptive hourly trajectories alongside strategy
    summary metrics into ordered CSV telemetry row dictionaries.
    """
    normalized = validate_simulation_results(results)
    scenario = normalized["scenario"]
    total_steps = normalized["total_steps"]
    summary = normalized["summary"]

    rows: List[Dict[str, Any]] = []
    strategy_specs = (
        ("fixed", summary["fixed_strategy"], normalized["fixed_history"]),
        ("adaptive", summary["adaptive_strategy"], normalized["adaptive_history"]),
    )

    for strategy_label, strat_summary, history in strategy_specs:
        for record in history:
            settings = record["settings"]
            vitals = record["vitals"]
            rec_info = record.get("recommendation") or {}
            if not isinstance(rec_info, dict):
                rec_info = {}

            urgency = str(rec_info.get("urgency_level", "NONE" if strategy_label == "fixed" else "LOW"))
            requires_approval = bool(rec_info.get("requires_clinician_approval", False))

            row: Dict[str, Any] = {
                "scenario": scenario,
                "total_steps": total_steps,
                "strategy": strategy_label,
                "step": int(record["step"]),
                "hour": int(record["hour"]),
                "predicted_risk": float(record["predicted_risk"]),
                "lung_injury_alert": bool(record["lung_injury_alert"]),
                "urgency_level": urgency,
                "requires_clinician_approval": requires_approval,
            }
            for s_key in REQUIRED_SETTINGS_KEYS:
                row[s_key] = settings[s_key]
            for v_key in REQUIRED_VITALS_KEYS:
                row[v_key] = vitals[v_key]
            for m_key in REQUIRED_SUMMARY_KEYS:
                row[f"strategy_{m_key}"] = strat_summary[m_key]

            rows.append(row)

    rows.sort(key=lambda r: (int(r["step"]), 0 if r["strategy"] == "fixed" else 1))
    return rows


def validate_telemetry_csv_rows(
    rows: Sequence[Dict[str, Any]],
    expected_steps: Optional[int] = None,
) -> None:
    """Validate flattened or parsed CSV telemetry rows against schema rules."""
    if not rows:
        raise ValueError("CSV telemetry export contains zero rows.")

    strategy_counts: Dict[str, int] = {"fixed": 0, "adaptive": 0}
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"CSV row {idx} must be a dictionary.")
        missing_cols = [col for col in CSV_TELEMETRY_COLUMNS if col not in row]
        if missing_cols:
            raise ValueError(f"CSV row {idx} missing columns: {missing_cols}.")

        strategy = str(row["strategy"]).strip()
        if strategy not in strategy_counts:
            raise ValueError(f"CSV row {idx} has unsupported strategy '{strategy}'.")
        strategy_counts[strategy] += 1

        if not str(row["scenario"]).strip():
            raise ValueError(f"CSV row {idx} has empty scenario value.")

        for bool_col in ("lung_injury_alert", "requires_clinician_approval"):
            val = row[bool_col]
            if isinstance(val, str):
                if val.strip().lower() not in {"true", "false"}:
                    raise ValueError(f"CSV row {idx} invalid bool in '{bool_col}': {val!r}.")
            elif not isinstance(val, bool):
                raise ValueError(f"CSV row {idx} invalid bool in '{bool_col}': {val!r}.")

        for num_col in _CSV_NUMERIC_COLUMNS:
            raw_val = row[num_col]
            try:
                parsed = float(raw_val) if isinstance(raw_val, str) else _require_finite_number(num_col, raw_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"CSV row {idx} invalid numeric '{num_col}': {raw_val!r}.") from exc
            if not math.isfinite(parsed):
                raise ValueError(f"CSV row {idx} non-finite numeric '{num_col}': {raw_val!r}.")

    if strategy_counts["fixed"] != strategy_counts["adaptive"] or strategy_counts["fixed"] == 0:
        raise ValueError(f"Imbalanced strategy row counts in CSV: {strategy_counts}.")
    if expected_steps is not None and strategy_counts["fixed"] != expected_steps:
        raise ValueError(
            f"Expected {expected_steps} steps per strategy in CSV, got {strategy_counts['fixed']}."
        )


def validate_exported_json(json_path: Union[str, Path]) -> Dict[str, Any]:
    """Load an exported JSON telemetry file and validate its full schema."""
    path = _resolve_output_path(json_path)
    if not path.is_file():
        raise ValueError(f"Exported JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return validate_simulation_results(payload)


def validate_exported_csv(csv_path: Union[str, Path]) -> List[Dict[str, str]]:
    """Load an exported CSV telemetry file and validate headers and row schemas."""
    path = _resolve_output_path(csv_path)
    if not path.is_file():
        raise ValueError(f"Exported CSV file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(CSV_TELEMETRY_COLUMNS):
            raise ValueError(
                f"CSV header mismatch. Expected {list(CSV_TELEMETRY_COLUMNS)}, got {reader.fieldnames}."
            )
        rows = list(reader)
    validate_telemetry_csv_rows(rows)
    return rows


def export_simulation_json(results: Dict[str, Any], output_path: Union[str, Path]) -> Path:
    """Validate simulation payload, create parent dirs if needed, and export JSON."""
    validated = validate_simulation_results(results)
    resolved = _resolve_output_path(output_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as f:
        json.dump(validated, f, allow_nan=False, indent=2)
    validate_exported_json(resolved)
    return resolved


def export_simulation_csv(results: Dict[str, Any], output_path: Union[str, Path]) -> Path:
    """Flatten, validate, create parent dirs if needed, and export CSV telemetry."""
    rows = build_telemetry_csv_rows(results)
    validate_telemetry_csv_rows(rows, expected_steps=int(results["total_steps"]))
    resolved = _resolve_output_path(output_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_TELEMETRY_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    validate_exported_csv(resolved)
    return resolved


def export_simulation_telemetry(
    results: Dict[str, Any],
    output_json: Optional[Union[str, Path]] = None,
    output_csv: Optional[Union[str, Path]] = None,
) -> Dict[str, Optional[Path]]:
    """Export simulation trajectories and summary metrics to JSON and/or CSV."""
    if output_json is None and output_csv is None:
        raise ValueError("At least one of output_json or output_csv must be specified.")

    json_written = export_simulation_json(results, output_json) if output_json is not None else None
    csv_written = export_simulation_csv(results, output_csv) if output_csv is not None else None
    return {"json_path": json_written, "csv_path": csv_written}


def run_closed_loop_benchmark(
    scenario: str = "acute_lung_injury",
    total_steps: int = 24,
    output_json: Optional[Union[str, Path]] = DEFAULT_OUTPUT_JSON,
    output_csv: Optional[Union[str, Path]] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """
    Execute deterministic closed-loop simulation comparing Fixed vs AI Adaptive
    strategies and optionally export validated JSON and CSV telemetry files.
    """
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps <= 0:
        raise ValueError(f"total_steps must be a positive integer, got {total_steps!r}.")

    sim = RespiratorySimulator()
    results = sim.run_comparative_simulation(scenario=scenario, total_steps=total_steps)
    validated = validate_simulation_results(results)

    if output_json is not None or output_csv is not None:
        export_simulation_telemetry(validated, output_json=output_json, output_csv=output_csv)

    if not quiet:
        s_fix = validated["summary"]["fixed_strategy"]
        s_ada = validated["summary"]["adaptive_strategy"]
        print("=" * 72)
        print("      PHYSIOLOGICAL SIMULATION: FIXED VS AI-ADAPTIVE VENTILATION")
        print("=" * 72)
        print("[Fixed Standard Ventilator Management]")
        print(f"  Minimum SpO2               : {s_fix['min_spo2']}%")
        print(f"  Mean SpO2                  : {s_fix['mean_spo2']}%")
        print(f"  Maximum Driving Pressure   : {s_fix['max_driving_pressure']} cmH2O")
        print(f"  Hours in Hypoxemia (<88%)  : {s_fix['hours_in_hypoxemia']} hours")
        print(f"  Hours in High Driving Press: {s_fix['hours_in_high_driving_pressure']} hours")
        print("\n[AI Adaptive Predictive Ventilator Management]")
        print(f"  Minimum SpO2               : {s_ada['min_spo2']}%")
        print(f"  Mean SpO2                  : {s_ada['mean_spo2']}%")
        print(f"  Maximum Driving Pressure   : {s_ada['max_driving_pressure']} cmH2O")
        print(f"  Hours in Hypoxemia (<88%)  : {s_ada['hours_in_hypoxemia']} hours")
        print(f"  Hours in High Driving Press: {s_ada['hours_in_high_driving_pressure']} hours")
        print("=" * 72)

    return validated


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for simulation execution and JSON/CSV export."""
    parser = argparse.ArgumentParser(
        description="Run closed-loop physiological simulation and export JSON/CSV telemetry."
    )
    parser.add_argument("--scenario", type=str, default="acute_lung_injury", help="Simulation scenario.")
    parser.add_argument("--total-steps", type=int, default=24, help="Simulation duration in hours.")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON, help="Output JSON path.")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV, help="Output CSV path.")
    parser.add_argument("--quiet", action="store_true", help="Suppress console summary output.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_closed_loop_benchmark(
        scenario=args.scenario,
        total_steps=args.total_steps,
        output_json=args.output_json,
        output_csv=args.output_csv,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()
