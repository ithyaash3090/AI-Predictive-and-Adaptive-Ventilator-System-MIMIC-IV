"""
Deterministic Synthetic & MIMIC-Calibrated Streaming Patient Telemetry Feed.

Generates hourly ICU bedside telemetry frames compatible with FastAPI REST
(/api/patient/telemetry, /api/recommendations) and WebSocket (/ws/telemetry)
dashboard consumers across normal, hypoxemic deterioration, and recovery
trajectories while enforcing strict physiological bounds.

Assigned for Week 10 Task 10.3 (Issue #245) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_COHORT_PATHS: Tuple[Path, ...] = (
    PROJECT_ROOT / "outputs" / "respiratory_cohort.csv",
    PROJECT_ROOT / "outputs" / "processed_mimic_cohort.csv",
)

DEFAULT_START_TIMESTAMP = "2026-01-01T00:00:00Z"

VALID_TRAJECTORIES: Tuple[str, ...] = (
    "normal",
    "hypoxemic_deterioration",
    "recovery",
)

_TRAJECTORY_ALIASES: Dict[str, str] = {
    "normal": "normal",
    "stable": "normal",
    "hypoxemic": "hypoxemic_deterioration",
    "deterioration": "hypoxemic_deterioration",
    "hypoxemic_deterioration": "hypoxemic_deterioration",
    "recovery": "recovery",
    "recovering": "recovery",
}

# Inclusive clinical safety & physiological validity bounds for emitted frames
PHYSIOLOGICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "spo2": (70.0, 100.0),
    "fio2": (0.21, 1.00),
    "peep": (5.0, 20.0),
    "plateau_pressure": (10.0, 38.0),
    "driving_pressure": (4.0, 25.0),
    "tidal_volume_ml": (200.0, 900.0),
    "respiratory_rate": (10.0, 35.0),
    "heart_rate": (45.0, 155.0),
    "mean_arterial_pressure": (45.0, 125.0),
    "pao2": (35.0, 350.0),
    "paco2": (25.0, 85.0),
    "ph": (7.05, 7.60),
    "lactate": (0.5, 10.0),
    "predicted_risk_xgb": (0.0, 1.0),
}

# Fallback clinical baseline medians when MIMIC-IV cohort CSV is unavailable
_DEFAULT_MIMIC_BASELINE: Dict[str, float] = {
    "spo2": 95.0,
    "fio2": 0.35,
    "peep": 6.0,
    "driving_pressure": 11.5,
    "respiratory_rate": 17.0,
    "heart_rate": 82.0,
    "mean_arterial_pressure": 78.0,
    "pao2": 92.0,
    "paco2": 40.0,
    "ph": 7.39,
    "lactate": 1.4,
}

# Parameterized trajectory endpoints: metric -> (start_value, end_value, noise_amp)
_TRAJECTORY_ENDPOINTS: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "normal": {
        "spo2": (96.0, 96.5, 0.4),
        "fio2": (0.30, 0.32, 0.01),
        "peep": (5.5, 6.0, 0.2),
        "driving_pressure": (10.5, 11.0, 0.3),
        "vt_per_kg": (6.2, 6.0, 0.1),
        "respiratory_rate": (15.0, 16.0, 0.5),
        "heart_rate": (76.0, 79.0, 2.0),
        "mean_arterial_pressure": (81.0, 80.0, 2.0),
        "pao2": (96.0, 98.0, 2.5),
        "paco2": (39.5, 40.5, 0.8),
        "ph": (7.40, 7.39, 0.01),
        "lactate": (1.1, 1.2, 0.1),
        "predicted_risk_xgb": (0.10, 0.14, 0.02),
    },
    "hypoxemic_deterioration": {
        "spo2": (95.0, 84.5, 0.5),
        "fio2": (0.35, 0.85, 0.01),
        "peep": (6.0, 14.0, 0.25),
        "driving_pressure": (11.0, 18.5, 0.35),
        "vt_per_kg": (6.4, 5.6, 0.1),
        "respiratory_rate": (16.0, 27.0, 0.6),
        "heart_rate": (82.0, 118.0, 2.5),
        "mean_arterial_pressure": (79.0, 62.0, 2.0),
        "pao2": (92.0, 50.0, 2.0),
        "paco2": (40.0, 55.0, 1.0),
        "ph": (7.39, 7.27, 0.015),
        "lactate": (1.3, 3.9, 0.15),
        "predicted_risk_xgb": (0.14, 0.89, 0.02),
    },
    "recovery": {
        "spo2": (85.5, 96.0, 0.45),
        "fio2": (0.78, 0.32, 0.01),
        "peep": (12.0, 6.0, 0.25),
        "driving_pressure": (17.0, 10.5, 0.3),
        "vt_per_kg": (5.6, 6.1, 0.1),
        "respiratory_rate": (25.0, 16.0, 0.5),
        "heart_rate": (110.0, 77.0, 2.0),
        "mean_arterial_pressure": (66.0, 81.0, 2.0),
        "pao2": (54.0, 96.0, 2.0),
        "paco2": (52.0, 40.0, 0.8),
        "ph": (7.30, 7.40, 0.01),
        "lactate": (3.2, 1.2, 0.1),
        "predicted_risk_xgb": (0.79, 0.12, 0.02),
    },
}


def normalize_trajectory(trajectory: str) -> str:
    """Validate and normalize a requested telemetry trajectory name."""
    if not isinstance(trajectory, str) or not trajectory.strip():
        raise ValueError("trajectory must be a non-empty string.")
    key = re.sub(r"[\s\-]+", "_", trajectory.strip().lower())
    if key not in _TRAJECTORY_ALIASES:
        valid = ", ".join(VALID_TRAJECTORIES)
        raise ValueError(f"Unsupported trajectory '{trajectory}'. Must be one of: {valid}.")
    return _TRAJECTORY_ALIASES[key]


def _clamp(metric_name: str, value: float) -> float:
    """Clamp value strictly within inclusive physiological bounds."""
    low, high = PHYSIOLOGICAL_BOUNDS[metric_name]
    return float(min(high, max(low, value)))


def _parse_iso_timestamp(timestamp_iso: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string."""
    normalized = timestamp_iso.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _median_sorted(values: List[float]) -> Optional[float]:
    """Compute median of a non-empty list of finite floats using stdlib only."""
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def load_mimic_baseline(cohort_path: Optional[Union[str, Path]] = None) -> Tuple[Dict[str, float], str]:
    """
    Load median respiratory baseline vitals from a MIMIC-IV cohort CSV when
    present, falling back cleanly to calibrated clinical defaults.
    """
    candidates: Tuple[Path, ...]
    if cohort_path is not None:
        candidates = (Path(cohort_path),)
    else:
        candidates = DEFAULT_COHORT_PATHS

    resolved: Optional[Path] = None
    for candidate in candidates:
        if candidate.is_file():
            resolved = candidate
            break

    if resolved is None:
        return dict(_DEFAULT_MIMIC_BASELINE), "synthetic"

    collected: Dict[str, List[float]] = {k: [] for k in _DEFAULT_MIMIC_BASELINE}
    try:
        with resolved.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                for col in collected:
                    raw = row.get(col)
                    if raw is None or raw == "":
                        continue
                    try:
                        val = float(raw)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(val):
                        collected[col].append(val)
    except OSError:
        return dict(_DEFAULT_MIMIC_BASELINE), "synthetic"

    baseline = dict(_DEFAULT_MIMIC_BASELINE)
    found_any = False
    for col, vals in collected.items():
        med = _median_sorted(vals)
        if med is not None:
            baseline[col] = _clamp(col, med) if col in PHYSIOLOGICAL_BOUNDS else med
            found_any = True

    return baseline, ("mimic_calibrated" if found_any else "synthetic")


def _validate_stream_params(steps: int, interval: float, pbw_kg: float) -> None:
    """Validate stream count, interval delay, and patient PBW inputs."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be a positive integer >= 1, got {steps!r}.")
    if isinstance(interval, bool) or not isinstance(interval, (int, float)):
        raise ValueError(f"interval must be a non-negative number, got {interval!r}.")
    if not math.isfinite(float(interval)) or float(interval) < 0.0:
        raise ValueError(f"interval must be finite and >= 0.0, got {interval!r}.")
    if isinstance(pbw_kg, bool) or not isinstance(pbw_kg, (int, float)):
        raise ValueError(f"pbw_kg must be numeric in [30.0, 180.0], got {pbw_kg!r}.")
    if not math.isfinite(float(pbw_kg)) or not (30.0 <= float(pbw_kg) <= 180.0):
        raise ValueError(f"pbw_kg must be in [30.0, 180.0] kg, got {pbw_kg!r}.")


def generate_telemetry_frame(
    trajectory: str,
    step: int,
    total_steps: int,
    rng: random.Random,
    baseline: Optional[Dict[str, float]] = None,
    source: str = "synthetic",
    stay_id: int = 30000001,
    subject_id: int = 10000001,
    pbw_kg: float = 70.0,
    start_time_iso: str = DEFAULT_START_TIMESTAMP,
) -> Dict[str, Any]:
    """Build one deterministic, physiologically bounded hourly telemetry frame."""
    canon_traj = normalize_trajectory(trajectory)
    if total_steps < 1 or step < 0 or step >= total_steps:
        raise ValueError(f"step must satisfy 0 <= step < total_steps ({total_steps}), got {step}.")

    progress = 0.0 if total_steps == 1 else step / float(total_steps - 1)
    spec = _TRAJECTORY_ENDPOINTS[canon_traj]
    base_ref = baseline or _DEFAULT_MIMIC_BASELINE

    def interp(metric: str) -> float:
        start_v, end_v, noise_amp = spec[metric]
        # Blend lightly toward MIMIC-IV cohort median on normal baseline only
        if canon_traj == "normal" and metric in base_ref:
            anchor_shift = 0.25 * (base_ref[metric] - _DEFAULT_MIMIC_BASELINE[metric])
            start_v += anchor_shift
            end_v += anchor_shift
        val = start_v + (end_v - start_v) * progress
        val += rng.uniform(-noise_amp, noise_amp)
        return val

    spo2 = round(_clamp("spo2", interp("spo2")), 1)
    fio2 = round(_clamp("fio2", interp("fio2")), 2)
    peep = round(_clamp("peep", interp("peep")), 1)
    driving_pressure = round(_clamp("driving_pressure", interp("driving_pressure")), 1)
    plateau_pressure = round(_clamp("plateau_pressure", peep + driving_pressure), 1)
    # Keep driving pressure strictly consistent with plateau_pressure - peep
    driving_pressure = round(_clamp("driving_pressure", plateau_pressure - peep), 1)

    vt_per_kg = max(4.0, min(8.0, interp("vt_per_kg")))
    tidal_volume_ml = round(_clamp("tidal_volume_ml", vt_per_kg * float(pbw_kg)), 1)
    respiratory_rate = int(round(_clamp("respiratory_rate", interp("respiratory_rate"))))
    heart_rate = round(_clamp("heart_rate", interp("heart_rate")), 1)
    map_mmhg = round(_clamp("mean_arterial_pressure", interp("mean_arterial_pressure")), 1)
    pao2 = round(_clamp("pao2", interp("pao2")), 1)
    paco2 = round(_clamp("paco2", interp("paco2")), 1)
    ph = round(_clamp("ph", interp("ph")), 2)
    lactate = round(_clamp("lactate", interp("lactate")), 2)
    predicted_risk = round(_clamp("predicted_risk_xgb", interp("predicted_risk_xgb")), 3)

    sf_ratio = round(spo2 / max(0.21, fio2), 1)
    pf_ratio = round(pao2 / max(0.21, fio2), 1)
    rox_index = round(sf_ratio / max(1.0, float(respiratory_rate)), 2)

    frame_dt = _parse_iso_timestamp(start_time_iso) + timedelta(hours=step)
    timestamp_str = frame_dt.isoformat().replace("+00:00", "Z")

    vitals: Dict[str, Any] = {
        "spo2": spo2,
        "fio2": fio2,
        "peep": peep,
        "plateau_pressure": plateau_pressure,
        "driving_pressure": driving_pressure,
        "tidal_volume": tidal_volume_ml,
        "tidal_volume_ml": tidal_volume_ml,
        "vt_per_kg_pbw": round(tidal_volume_ml / float(pbw_kg), 2),
        "respiratory_rate": respiratory_rate,
        "heart_rate": heart_rate,
        "mean_arterial_pressure": map_mmhg,
        "pao2": pao2,
        "paco2": paco2,
        "ph": ph,
        "lactate": lactate,
        "sf_ratio": sf_ratio,
        "pf_ratio": pf_ratio,
        "rox_index": rox_index,
        "predicted_risk_xgb": predicted_risk,
    }

    latest_telemetry: Dict[str, Any] = {
        **vitals,
        "hour_from_intime": step,
        "timestamp": timestamp_str,
    }

    is_ards = canon_traj in ("hypoxemic_deterioration", "recovery")
    return {
        "type": "telemetry_snapshot",
        "source": source,
        "trajectory": canon_traj,
        "stay_id": int(stay_id),
        "subject_id": int(subject_id),
        "step": step,
        "hour_from_intime": step,
        "timestamp": timestamp_str,
        "demographics": {
            "stay_id": int(stay_id),
            "subject_id": int(subject_id),
            "age": 64,
            "gender": "M",
            "pbw_kg": round(float(pbw_kg), 1),
            "has_ards": is_ards,
            "has_copd": False,
        },
        "vitals": vitals,
        "latest_telemetry": latest_telemetry,
    }


def iter_telemetry_stream(
    trajectory: str = "hypoxemic_deterioration",
    steps: int = 24,
    interval: float = 0.0,
    stay_id: int = 30000001,
    subject_id: int = 10000001,
    pbw_kg: float = 70.0,
    seed: int = 42,
    use_mimic_calibration: bool = True,
    cohort_path: Optional[Union[str, Path]] = None,
    start_time_iso: str = DEFAULT_START_TIMESTAMP,
) -> Iterator[Dict[str, Any]]:
    """Yield deterministic hourly telemetry frames for live REST/WebSocket testing."""
    canon_traj = normalize_trajectory(trajectory)
    _validate_stream_params(steps=steps, interval=interval, pbw_kg=pbw_kg)

    rng = random.Random(seed)
    if use_mimic_calibration:
        baseline, source = load_mimic_baseline(cohort_path=cohort_path)
    else:
        baseline, source = dict(_DEFAULT_MIMIC_BASELINE), "synthetic"

    for step in range(steps):
        yield generate_telemetry_frame(
            trajectory=canon_traj,
            step=step,
            total_steps=steps,
            rng=rng,
            baseline=baseline,
            source=source,
            stay_id=stay_id,
            subject_id=subject_id,
            pbw_kg=pbw_kg,
            start_time_iso=start_time_iso,
        )
        if interval > 0.0 and step < steps - 1:
            time.sleep(interval)


def generate_telemetry_stream(
    trajectory: str = "hypoxemic_deterioration",
    steps: int = 24,
    stay_id: int = 30000001,
    subject_id: int = 10000001,
    pbw_kg: float = 70.0,
    seed: int = 42,
    use_mimic_calibration: bool = True,
    cohort_path: Optional[Union[str, Path]] = None,
    start_time_iso: str = DEFAULT_START_TIMESTAMP,
) -> List[Dict[str, Any]]:
    """Return a complete list of deterministic hourly telemetry frames."""
    return list(
        iter_telemetry_stream(
            trajectory=trajectory,
            steps=steps,
            interval=0.0,
            stay_id=stay_id,
            subject_id=subject_id,
            pbw_kg=pbw_kg,
            seed=seed,
            use_mimic_calibration=use_mimic_calibration,
            cohort_path=cohort_path,
            start_time_iso=start_time_iso,
        )
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for mock streaming telemetry generation."""
    parser = argparse.ArgumentParser(
        description="Generate deterministic hourly patient telemetry frames (NDJSON or JSON array)."
    )
    parser.add_argument(
        "--trajectory",
        type=str,
        default="hypoxemic_deterioration",
        help="Trajectory mode: normal, hypoxemic_deterioration, or recovery.",
    )
    parser.add_argument("--steps", type=int, default=24, help="Number of hourly frames to emit.")
    parser.add_argument(
        "--interval",
        type=float,
        default=0.0,
        help="Delay in seconds between emitted frames (0.0 for immediate output).",
    )
    parser.add_argument("--stay-id", type=int, default=30000001, help="Synthetic ICU stay_id.")
    parser.add_argument("--subject-id", type=int, default=10000001, help="Synthetic patient subject_id.")
    parser.add_argument("--pbw-kg", type=float, default=70.0, help="Predicted Body Weight in kg.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--no-mimic-calibration",
        action="store_true",
        help="Use static clinical defaults instead of reading outputs/respiratory_cohort.csv.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save emitted frames as a JSON array.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress stdout frame output (useful with --output-json).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    emitted: List[Dict[str, Any]] = []
    for frame in iter_telemetry_stream(
        trajectory=args.trajectory,
        steps=args.steps,
        interval=args.interval,
        stay_id=args.stay_id,
        subject_id=args.subject_id,
        pbw_kg=args.pbw_kg,
        seed=args.seed,
        use_mimic_calibration=not args.no_mimic_calibration,
    ):
        emitted.append(frame)
        if not args.quiet:
            print(json.dumps(frame), flush=True)

    if args.output_json is not None:
        out_path = Path(args.output_json)
        if not out_path.is_absolute():
            out_path = PROJECT_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(emitted, f, indent=2)


if __name__ == "__main__":
    main()
