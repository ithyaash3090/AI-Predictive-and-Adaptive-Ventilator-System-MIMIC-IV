"""
API Endpoint Latency & Simulation Telemetry Bounds Report Generator.

Measures p50/p95/p99 latency via FastAPI TestClient across core clinical API
endpoints:
- GET  /api/patients
- GET  /api/patient/{stay_id}
- GET  /api/benchmark
- POST /api/adaptive/recommend
- POST /api/simulation/run

Validates simulation telemetry bounds (SpO2, PaO2, PaCO2, pH, FiO2, PEEP,
Vt/kg PBW) across multiple clinical scenarios, and exports:
- Structured JSON summary to outputs/api_benchmarks_summary.json
- Zero-emoji Markdown report to outputs/api_benchmarks_report.md

Assigned for Week 10 Task 10.1 (Issue #243).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.controller import SafetyConstraints
from src.adaptive.profiles import get_physiological_profile, list_physiological_profiles
from src.adaptive.simulator import RespiratorySimulator
from src.web.app import app

DEFAULT_OUTPUT_JSON = Path("outputs") / "api_benchmarks_summary.json"
DEFAULT_OUTPUT_MD = Path("outputs") / "api_benchmarks_report.md"

TELEMETRY_BOUNDS: Dict[str, Tuple[float, float, str]] = {
    "spo2": (50.0, 100.0, "%"),
    "pao2": (30.0, 450.0, "mmHg"),
    "paco2": (22.0, 90.0, "mmHg"),
    "ph": (6.95, 7.60, "pH"),
}


def compute_latency_stats(latencies_ms: Sequence[float]) -> Dict[str, float]:
    """Computes p50, p95, p99, mean, min, max latency statistics in milliseconds."""
    arr = np.asarray(latencies_ms, dtype=np.float64).ravel()
    if len(arr) == 0:
        raise ValueError("latencies_ms must be non-empty.")
    return {
        "n_runs": int(len(arr)),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def benchmark_endpoint(
    request_fn: Callable[[], Any],
    endpoint_name: str,
    n_runs: int = 15,
    n_warmup: int = 2,
) -> Dict[str, Any]:
    """Measures FastAPI TestClient endpoint latency and verifies HTTP 200 status."""
    if n_runs < 1:
        raise ValueError(f"n_runs must be >= 1, got {n_runs}")

    for _ in range(max(0, n_warmup)):
        resp = request_fn()
        if resp.status_code != 200:
            raise RuntimeError(f"Warmup request to {endpoint_name} returned HTTP {resp.status_code}")

    latencies_ms: List[float] = []
    status_ok = True
    for _ in range(n_runs):
        t0 = time.perf_counter()
        resp = request_fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        if resp.status_code != 200:
            status_ok = False

    stats = compute_latency_stats(latencies_ms)
    return {
        "endpoint": endpoint_name,
        "status_ok": status_ok,
        **stats,
    }


def measure_all_api_endpoints(
    client: Optional[TestClient] = None,
    n_runs: int = 15,
    n_warmup: int = 2,
) -> List[Dict[str, Any]]:
    """Measures p50/p95/p99 latency across all 5 core FastAPI endpoints."""
    tc = client or TestClient(app)

    patients_resp = tc.get("/api/patients")
    if patients_resp.status_code != 200:
        raise RuntimeError(f"Failed to query /api/patients: HTTP {patients_resp.status_code}")
    patients_data = patients_resp.json().get("patients", [])
    sample_stay_id = int(patients_data[0]["stay_id"]) if patients_data else 30057454

    recommend_payload = {
        "stay_id": sample_stay_id,
        "spo2": 88.0,
        "respiratory_rate": 22,
        "fio2": 0.45,
        "peep": 8.0,
        "tidal_volume_ml": 420.0,
        "plateau_pressure": 24.0,
        "driving_pressure": 13.0,
        "ph": 7.36,
        "paco2": 44.0,
        "pbw_kg": 70.0,
        "predicted_risk": 0.72,
        "is_ards_or_copd": True,
    }
    sim_payload = {
        "initial_fio2": 0.35,
        "initial_peep": 5.0,
        "initial_tidal_volume_ml": 480.0,
        "initial_respiratory_rate": 16,
        "compliance_drop_severity": 0.8,
        "shunt_spike_severity": 0.8,
        "total_steps": 24,
    }

    endpoints: List[Tuple[str, Callable[[], Any]]] = [
        ("GET /api/patients", lambda: tc.get("/api/patients")),
        (f"GET /api/patient/{{stay_id}}", lambda: tc.get(f"/api/patient/{sample_stay_id}")),
        ("GET /api/benchmark", lambda: tc.get("/api/benchmark")),
        ("POST /api/adaptive/recommend", lambda: tc.post("/api/adaptive/recommend", json=recommend_payload)),
        ("POST /api/simulation/run", lambda: tc.post("/api/simulation/run", json=sim_payload)),
    ]

    return [
        benchmark_endpoint(fn, name, n_runs=n_runs, n_warmup=n_warmup)
        for name, fn in endpoints
    ]


def validate_simulation_telemetry_bounds(
    sim_result: Mapping[str, Any],
    scenario_label: str,
    constraints: Optional[SafetyConstraints] = None,
) -> Dict[str, Any]:
    """
    Validates physiological vitals and adaptive ventilator settings bounds
    across all hourly steps in a simulation result.
    """
    c = constraints or SafetyConstraints()
    adaptive_hist = sim_result.get("adaptive_history", [])
    if not adaptive_hist:
        raise ValueError(f"Simulation result for {scenario_label} has empty adaptive_history.")

    spo2_vals = [float(r["vitals"]["spo2"]) for r in adaptive_hist]
    pao2_vals = [float(r["vitals"]["pao2"]) for r in adaptive_hist]
    paco2_vals = [float(r["vitals"]["paco2"]) for r in adaptive_hist]
    ph_vals = [float(r["vitals"]["ph"]) for r in adaptive_hist]
    fio2_vals = [float(r["settings"]["fio2"]) for r in adaptive_hist]
    peep_vals = [float(r["settings"]["peep"]) for r in adaptive_hist]
    vt_kg_vals = [float(r["vitals"]["vt_per_kg_pbw"]) for r in adaptive_hist]

    violations: List[str] = []
    checks = {
        "spo2": (min(spo2_vals), max(spo2_vals), TELEMETRY_BOUNDS["spo2"][0], TELEMETRY_BOUNDS["spo2"][1]),
        "pao2": (min(pao2_vals), max(pao2_vals), TELEMETRY_BOUNDS["pao2"][0], TELEMETRY_BOUNDS["pao2"][1]),
        "paco2": (min(paco2_vals), max(paco2_vals), TELEMETRY_BOUNDS["paco2"][0], TELEMETRY_BOUNDS["paco2"][1]),
        "ph": (min(ph_vals), max(ph_vals), TELEMETRY_BOUNDS["ph"][0], TELEMETRY_BOUNDS["ph"][1]),
        "fio2": (min(fio2_vals), max(fio2_vals), c.min_fio2, c.max_fio2),
        "peep": (min(peep_vals), max(peep_vals), c.min_peep, c.max_peep),
        "vt_per_kg_pbw": (min(vt_kg_vals), max(vt_kg_vals), c.min_vt_per_kg, c.max_vt_per_kg),
    }
    for metric_name, (obs_min, obs_max, b_min, b_max) in checks.items():
        if obs_min < b_min - 1e-6 or obs_max > b_max + 1e-6:
            violations.append(f"{metric_name} [{obs_min:.2f}, {obs_max:.2f}] outside [{b_min:.2f}, {b_max:.2f}]")

    return {
        "scenario": scenario_label,
        "steps": int(len(adaptive_hist)),
        "spo2_range": [round(min(spo2_vals), 2), round(max(spo2_vals), 2)],
        "pao2_range": [round(min(pao2_vals), 2), round(max(pao2_vals), 2)],
        "paco2_range": [round(min(paco2_vals), 2), round(max(paco2_vals), 2)],
        "ph_range": [round(min(ph_vals), 2), round(max(ph_vals), 2)],
        "fio2_range": [round(min(fio2_vals), 2), round(max(fio2_vals), 2)],
        "peep_range": [round(min(peep_vals), 1), round(max(peep_vals), 1)],
        "vt_per_kg_range": [round(min(vt_kg_vals), 2), round(max(vt_kg_vals), 2)],
        "bounds_passed": len(violations) == 0,
        "violations": violations,
    }


def validate_scenarios_telemetry() -> List[Dict[str, Any]]:
    """Runs comparative simulation across preset clinical profiles and validates bounds."""
    constraints = SafetyConstraints()
    results: List[Dict[str, Any]] = []

    for profile_key in list_physiological_profiles():
        prof = get_physiological_profile(profile_key)
        lung_state = prof.to_lung_state()
        sim = RespiratorySimulator(patient_state=lung_state)
        sim_res = sim.run_comparative_simulation(scenario="acute_lung_injury", total_steps=24)
        results.append(
            validate_simulation_telemetry_bounds(
                sim_result=sim_res,
                scenario_label=f"{prof.name} (24h ALI)",
                constraints=constraints,
            )
        )
    return results


def format_api_benchmarks_markdown(
    endpoint_stats: Sequence[Mapping[str, Any]],
    telemetry_checks: Sequence[Mapping[str, Any]],
) -> str:
    """Formats a strict zero-emoji Markdown summary report."""
    all_http_ok = all(bool(e["status_ok"]) for e in endpoint_stats)
    all_bounds_ok = all(bool(t["bounds_passed"]) for t in telemetry_checks)

    lines = [
        "# API Endpoint Latency & Simulation Telemetry Bounds Report",
        "",
        "## Executive Summary",
        "",
        f"- **Endpoints Benchmarked**: {len(endpoint_stats)} (All HTTP 200: {'Yes' if all_http_ok else 'No'})",
        f"- **Clinical Simulation Scenarios Validated**: {len(telemetry_checks)} (All Bounds Passed: {'Yes' if all_bounds_ok else 'No'})",
        "",
        "## Table 1: FastAPI Endpoint Latency Summary (TestClient, ms)",
        "",
        "| Endpoint | Runs | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | Min / Max (ms) | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for e in endpoint_stats:
        status = "PASS" if e["status_ok"] else "FAIL"
        lines.append(
            f"| `{e['endpoint']}` | {e['n_runs']} | {e['p50_ms']:.3f} | "
            f"{e['p95_ms']:.3f} | {e['p99_ms']:.3f} | {e['mean_ms']:.3f} | "
            f"{e['min_ms']:.2f} / {e['max_ms']:.2f} | {status} |"
        )

    lines.extend([
        "",
        "## Table 2: Simulation Telemetry & Safety Bounds Validation",
        "",
        "| Clinical Scenario | Steps | SpO2 (%) | PaO2 (mmHg) | FiO2 | PEEP (cmH2O) | Vt (mL/kg) | Bounds |",
        "| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for t in telemetry_checks:
        status = "PASS" if t["bounds_passed"] else "FAIL"
        lines.append(
            f"| {t['scenario']} | {t['steps']} | "
            f"[{t['spo2_range'][0]:.1f}, {t['spo2_range'][1]:.1f}] | "
            f"[{t['pao2_range'][0]:.1f}, {t['pao2_range'][1]:.1f}] | "
            f"[{t['fio2_range'][0]:.2f}, {t['fio2_range'][1]:.2f}] | "
            f"[{t['peep_range'][0]:.1f}, {t['peep_range'][1]:.1f}] | "
            f"[{t['vt_per_kg_range'][0]:.2f}, {t['vt_per_kg_range'][1]:.2f}] | {status} |"
        )
    lines.append("")
    return "\n".join(lines)


def export_api_benchmarks_report(
    endpoint_stats: Sequence[Mapping[str, Any]],
    telemetry_checks: Sequence[Mapping[str, Any]],
    output_json: Path,
    output_md: Path,
) -> Tuple[Path, Path]:
    """Exports structured JSON and zero-emoji Markdown reports."""
    output_json = Path(output_json)
    output_md = Path(output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "endpoints": [dict(e) for e in endpoint_stats],
        "telemetry_scenarios": [dict(t) for t in telemetry_checks],
        "all_endpoints_ok": all(bool(e["status_ok"]) for e in endpoint_stats),
        "all_telemetry_bounds_passed": all(bool(t["bounds_passed"]) for t in telemetry_checks),
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_text = format_api_benchmarks_markdown(endpoint_stats, telemetry_checks)
    output_md.write_text(md_text, encoding="utf-8")
    return output_json, output_md


def run_api_benchmarks(
    output_json: Optional[Path] = None,
    output_md: Optional[Path] = None,
    n_runs: int = 15,
    n_warmup: int = 2,
    quiet: bool = False,
) -> int:
    """Runs API endpoint latency benchmarking and simulation telemetry bound checks."""
    target_json = Path(output_json) if output_json else (PROJECT_ROOT / DEFAULT_OUTPUT_JSON)
    target_md = Path(output_md) if output_md else (PROJECT_ROOT / DEFAULT_OUTPUT_MD)
    if not target_json.is_absolute():
        target_json = PROJECT_ROOT / target_json
    if not target_md.is_absolute():
        target_md = PROJECT_ROOT / target_md

    try:
        endpoint_stats = measure_all_api_endpoints(n_runs=n_runs, n_warmup=n_warmup)
        telemetry_checks = validate_scenarios_telemetry()
    except Exception as exc:
        print(f"[ERROR] Failed to run API benchmarks: {exc}", file=sys.stderr)
        return 1

    export_api_benchmarks_report(
        endpoint_stats=endpoint_stats,
        telemetry_checks=telemetry_checks,
        output_json=target_json,
        output_md=target_md,
    )

    all_ok = (
        all(bool(e["status_ok"]) for e in endpoint_stats)
        and all(bool(t["bounds_passed"]) for t in telemetry_checks)
    )

    if not quiet:
        print("=" * 92)
        print("FASTAPI ENDPOINT LATENCY & SIMULATION TELEMETRY BOUNDS REPORT")
        print("=" * 92)
        for e in endpoint_stats:
            print(
                f"  {e['endpoint']:<30} | p50={e['p50_ms']:>7.2f}ms | p95={e['p95_ms']:>7.2f}ms | "
                f"p99={e['p99_ms']:>7.2f}ms | {'PASS' if e['status_ok'] else 'FAIL'}"
            )
        print("-" * 92)
        for t in telemetry_checks:
            print(
                f"  {t['scenario']:<30} | SpO2={t['spo2_range']} | PEEP={t['peep_range']} | "
                f"{'PASS' if t['bounds_passed'] else 'FAIL'}"
            )
        print("=" * 92)
        print(f"[INFO] JSON summary saved to:    {target_json.as_posix()}")
        print(f"[INFO] Markdown report saved to: {target_md.as_posix()}")

    return 0 if all_ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FastAPI endpoints and simulation telemetry bounds.")
    parser.add_argument("--output-json", type=Path, default=None, help="Output JSON path.")
    parser.add_argument("--output-md", type=Path, default=None, help="Output Markdown path.")
    parser.add_argument("--n-runs", type=int, default=15, help="Timed runs per endpoint (default: 15).")
    parser.add_argument("--n-warmup", type=int, default=2, help="Warmup runs per endpoint (default: 2).")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    args = parser.parse_args()

    exit_code = run_api_benchmarks(
        output_json=args.output_json,
        output_md=args.output_md,
        n_runs=args.n_runs,
        n_warmup=args.n_warmup,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
