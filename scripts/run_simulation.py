"""
Closed-loop physiological respiratory simulation benchmark comparing Fixed Standard
Ventilator Management vs AI-Adaptive Bounded Control across 24-hour trajectories.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.simulator import RespiratorySimulator

DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "outputs" / "simulation_results.json"


def run_closed_loop_benchmark(
    scenario: str = "acute_lung_injury",
    total_steps: int = 24,
    output_json: Optional[Path] = DEFAULT_OUTPUT_JSON,
    quiet: bool = False,
) -> Dict[str, Any]:
    """
    Execute deterministic closed-loop simulation comparing Fixed vs AI Adaptive
    strategies and persist structured JSON results.
    """
    sim = RespiratorySimulator()
    results = sim.run_comparative_simulation(scenario=scenario, total_steps=total_steps)

    if output_json is not None:
        out_path = Path(output_json)
        if not out_path.is_absolute():
            out_path = PROJECT_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, default=lambda o: getattr(o, "__dict__", str(o)), indent=2)

    if not quiet:
        s_fix = results["summary"]["fixed_strategy"]
        s_ada = results["summary"]["adaptive_strategy"]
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

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run closed-loop physiological simulation benchmark."
    )
    parser.add_argument("--scenario", type=str, default="acute_lung_injury", help="Simulation scenario.")
    parser.add_argument("--total-steps", type=int, default=24, help="Simulation duration in hours.")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON, help="Output JSON path.")
    parser.add_argument("--quiet", action="store_true", help="Suppress console output.")
    args = parser.parse_args()

    run_closed_loop_benchmark(
        scenario=args.scenario,
        total_steps=args.total_steps,
        output_json=args.output_json,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()
