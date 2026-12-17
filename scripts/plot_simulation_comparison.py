"""
24-Hour Acute Lung Injury Simulation Comparison Plotter.

Compares Fixed Settings vs AI Adaptive Strategy across a 24-hour acute lung
injury trajectory using RespiratorySimulator.run_comparative_simulation():
1. SpO2 (%) with hypoxemia threshold (SpO2 < 90%) and hypoxemic-hour annotations
2. FiO2 (fraction) titration trajectory
3. PEEP (cmH2O) titration trajectory
4. Driving Pressure (cmH2O) with DeltaP > 14 cmH2O limit and high-DP annotations

Saves high-resolution 2x2 figure to outputs/simulation_comparison_24h.png
(closing figures via plt.close('all')).

Assigned for Week 9 Task 9.9 (Issue #229).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.simulator import RespiratorySimulator

DEFAULT_OUTPUT_PNG = Path("outputs") / "simulation_comparison_24h.png"


def extract_simulation_trajectories(
    sim_result: Mapping[str, Any],
    hypoxemia_threshold: float = 90.0,
    dp_threshold: float = 14.0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Extracts hourly Fixed vs AI Adaptive trajectories and computes comparative
    hypoxemic (SpO2 < 90%) and high driving pressure (DeltaP > 14 cmH2O) metrics.
    """
    fixed_hist = sim_result["fixed_history"]
    adapt_hist = sim_result["adaptive_history"]
    if len(fixed_hist) != len(adapt_hist) or len(fixed_hist) == 0:
        raise ValueError("Simulation history must be non-empty and equal length for both strategies.")

    rows: List[Dict[str, Any]] = []
    for f_rec, a_rec in zip(fixed_hist, adapt_hist):
        rows.append(
            {
                "hour": int(f_rec["hour"]),
                "predicted_risk": float(f_rec["predicted_risk"]),
                "fixed_spo2": float(f_rec["vitals"]["spo2"]),
                "adaptive_spo2": float(a_rec["vitals"]["spo2"]),
                "fixed_fio2": float(f_rec["settings"]["fio2"]),
                "adaptive_fio2": float(a_rec["settings"]["fio2"]),
                "fixed_peep": float(f_rec["settings"]["peep"]),
                "adaptive_peep": float(a_rec["settings"]["peep"]),
                "fixed_dp": float(f_rec["vitals"]["driving_pressure"]),
                "adaptive_dp": float(a_rec["vitals"]["driving_pressure"]),
                "fixed_pplat": float(f_rec["vitals"]["plateau_pressure"]),
                "adaptive_pplat": float(a_rec["vitals"]["plateau_pressure"]),
            }
        )

    df = pd.DataFrame(rows)
    metrics = {
        "total_hours": int(len(df)),
        "hypoxemia_threshold_pct": float(hypoxemia_threshold),
        "dp_threshold_cmh2o": float(dp_threshold),
        "fixed": {
            "min_spo2": float(df["fixed_spo2"].min()),
            "mean_spo2": round(float(df["fixed_spo2"].mean()), 2),
            "max_dp": float(df["fixed_dp"].max()),
            "mean_dp": round(float(df["fixed_dp"].mean()), 2),
            "hypoxemic_hours_lt90": int((df["fixed_spo2"] < hypoxemia_threshold).sum()),
            "high_dp_hours_gt14": int((df["fixed_dp"] > dp_threshold).sum()),
        },
        "adaptive": {
            "min_spo2": float(df["adaptive_spo2"].min()),
            "mean_spo2": round(float(df["adaptive_spo2"].mean()), 2),
            "max_dp": float(df["adaptive_dp"].max()),
            "mean_dp": round(float(df["adaptive_dp"].mean()), 2),
            "hypoxemic_hours_lt90": int((df["adaptive_spo2"] < hypoxemia_threshold).sum()),
            "high_dp_hours_gt14": int((df["adaptive_dp"] > dp_threshold).sum()),
        },
    }
    return df, metrics


def render_simulation_comparison(
    df: pd.DataFrame,
    metrics: Mapping[str, Any],
    output_path: Path,
    dpi: int = 300,
) -> Path:
    """
    Renders a 2x2 comparative figure (SpO2, FiO2, PEEP, Driving Pressure) with
    hypoxemic (SpO2 < 90%) and high driving pressure (DeltaP > 14 cmH2O)
    annotations, saving to output_path and closing figures via plt.close('all').
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    hours = df["hour"].to_numpy(dtype=float)
    hypox_thr = float(metrics.get("hypoxemia_threshold_pct", 90.0))
    dp_thr = float(metrics.get("dp_threshold_cmh2o", 14.0))
    f_m = metrics["fixed"]
    a_m = metrics["adaptive"]

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0), constrained_layout=True)
        ax_spo2, ax_fio2 = axes[0, 0], axes[0, 1]
        ax_peep, ax_dp = axes[1, 0], axes[1, 1]

        # 1. SpO2 Trajectory + Hypoxemic Hours (<90%)
        ax_spo2.plot(
            hours, df["fixed_spo2"], color="#d90429", linestyle="--",
            linewidth=2.2, marker="x", markersize=5, label="Fixed Settings",
        )
        ax_spo2.plot(
            hours, df["adaptive_spo2"], color="#2a9d8f", linestyle="-",
            linewidth=2.5, marker="o", markersize=5, label="AI Adaptive Strategy",
        )
        ax_spo2.axhline(hypox_thr, color="#6c757d", linestyle=":", linewidth=1.6, label=f"Hypoxemia Limit (SpO2 < {hypox_thr:.0f}%)")
        ax_spo2.axhspan(70.0, hypox_thr, color="#d90429", alpha=0.08)

        fixed_hypox = df[df["fixed_spo2"] < hypox_thr]
        if not fixed_hypox.empty:
            ax_spo2.scatter(
                fixed_hypox["hour"], fixed_hypox["fixed_spo2"],
                color="#d90429", s=45, zorder=5,
            )
        adapt_hypox = df[df["adaptive_spo2"] < hypox_thr]
        if not adapt_hypox.empty:
            ax_spo2.scatter(
                adapt_hypox["hour"], adapt_hypox["adaptive_spo2"],
                color="#2a9d8f", edgecolor="#111111", s=45, zorder=5,
            )

        ax_spo2.text(
            0.03,
            0.06,
            f"Hypoxemic Hours (SpO2 < 90%):\nFixed = {f_m['hypoxemic_hours_lt90']}h | Adaptive = {a_m['hypoxemic_hours_lt90']}h",
            transform=ax_spo2.transAxes,
            fontsize=8.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#adb5bd", "alpha": 0.93},
        )
        ax_spo2.set_title("Oxygenation Response: SpO2 Trajectory", fontsize=12, fontweight="bold")
        ax_spo2.set_xlabel("Simulation Hour", fontsize=10, fontweight="semibold")
        ax_spo2.set_ylabel("SpO2 (%)", fontsize=10, fontweight="semibold")
        ax_spo2.set_ylim(min(82.0, float(df["fixed_spo2"].min()) - 2.0), 100.5)
        ax_spo2.grid(True, linestyle="--", alpha=0.4)
        ax_spo2.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

        # 2. FiO2 Trajectory
        ax_fio2.plot(
            hours, df["fixed_fio2"], color="#d90429", linestyle="--",
            linewidth=2.2, marker="x", markersize=5, label="Fixed Settings",
        )
        ax_fio2.plot(
            hours, df["adaptive_fio2"], color="#1d3557", linestyle="-",
            linewidth=2.5, marker="o", markersize=5, label="AI Adaptive Strategy",
        )
        ax_fio2.set_title("Inspired Oxygen Titration: FiO2", fontsize=12, fontweight="bold")
        ax_fio2.set_xlabel("Simulation Hour", fontsize=10, fontweight="semibold")
        ax_fio2.set_ylabel("FiO2 (Fraction)", fontsize=10, fontweight="semibold")
        ax_fio2.set_ylim(0.25, 1.05)
        ax_fio2.grid(True, linestyle="--", alpha=0.4)
        ax_fio2.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

        # 3. PEEP Trajectory
        ax_peep.plot(
            hours, df["fixed_peep"], color="#d90429", linestyle="--",
            linewidth=2.2, marker="x", markersize=5, label="Fixed Settings",
        )
        ax_peep.plot(
            hours, df["adaptive_peep"], color="#1d3557", linestyle="-",
            linewidth=2.5, marker="o", markersize=5, label="AI Adaptive Strategy",
        )
        ax_peep.set_title("Alveolar Recruitment: PEEP Titration", fontsize=12, fontweight="bold")
        ax_peep.set_xlabel("Simulation Hour", fontsize=10, fontweight="semibold")
        ax_peep.set_ylabel("PEEP (cmH2O)", fontsize=10, fontweight="semibold")
        ax_peep.grid(True, linestyle="--", alpha=0.4)
        ax_peep.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

        # 4. Driving Pressure Trajectory + High DP Hours (>14 cmH2O)
        ax_dp.plot(
            hours, df["fixed_dp"], color="#d90429", linestyle="--",
            linewidth=2.2, marker="x", markersize=5, label="Fixed Settings",
        )
        ax_dp.plot(
            hours, df["adaptive_dp"], color="#2a9d8f", linestyle="-",
            linewidth=2.5, marker="o", markersize=5, label="AI Adaptive Strategy",
        )
        ax_dp.axhline(dp_thr, color="#6c757d", linestyle=":", linewidth=1.6, label=f"Safety Limit (DeltaP <= {dp_thr:.0f} cmH2O)")
        max_dp_y = max(20.0, float(df["fixed_dp"].max()) + 2.0)
        ax_dp.axhspan(dp_thr, max_dp_y, color="#d90429", alpha=0.08)

        fixed_high_dp = df[df["fixed_dp"] > dp_thr]
        if not fixed_high_dp.empty:
            ax_dp.scatter(
                fixed_high_dp["hour"], fixed_high_dp["fixed_dp"],
                color="#d90429", s=45, zorder=5,
            )
        adapt_high_dp = df[df["adaptive_dp"] > dp_thr]
        if not adapt_high_dp.empty:
            ax_dp.scatter(
                adapt_high_dp["hour"], adapt_high_dp["adaptive_dp"],
                color="#2a9d8f", edgecolor="#111111", s=45, zorder=5,
            )

        ax_dp.text(
            0.03,
            0.78,
            f"High Driving Pressure (DeltaP > 14):\nFixed = {f_m['high_dp_hours_gt14']}h | Adaptive = {a_m['high_dp_hours_gt14']}h",
            transform=ax_dp.transAxes,
            fontsize=8.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#adb5bd", "alpha": 0.93},
        )
        ax_dp.set_title("Lung Strain Protection: Driving Pressure (DeltaP)", fontsize=12, fontweight="bold")
        ax_dp.set_xlabel("Simulation Hour", fontsize=10, fontweight="semibold")
        ax_dp.set_ylabel("Driving Pressure (cmH2O)", fontsize=10, fontweight="semibold")
        ax_dp.set_ylim(5.0, max_dp_y)
        ax_dp.grid(True, linestyle="--", alpha=0.4)
        ax_dp.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

        fig.suptitle(
            "24-Hour Acute Lung Injury Simulation: Fixed Settings vs AI Adaptive Strategy",
            fontsize=13.5,
            fontweight="bold",
        )

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def run_simulation_comparison(
    output_png: Optional[Path] = None,
    total_steps: int = 24,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Runs 24-hour ALI comparative simulation and renders simulation_comparison_24h.png."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png

    sim = RespiratorySimulator()
    sim_result = sim.run_comparative_simulation(
        scenario="acute_lung_injury",
        total_steps=total_steps,
    )
    df, metrics = extract_simulation_trajectories(sim_result)
    render_simulation_comparison(df=df, metrics=metrics, output_path=target_png, dpi=dpi)

    if not quiet:
        f_m = metrics["fixed"]
        a_m = metrics["adaptive"]
        print("=" * 84)
        print("24-HOUR ACUTE LUNG INJURY SIMULATION: FIXED VS AI ADAPTIVE STRATEGY")
        print("=" * 84)
        print(
            f"  Fixed Settings       | Min SpO2={f_m['min_spo2']:.1f}% | Mean SpO2={f_m['mean_spo2']:.1f}% | "
            f"Hypoxemia(<90%)={f_m['hypoxemic_hours_lt90']}h | High DP(>14)={f_m['high_dp_hours_gt14']}h"
        )
        print(
            f"  AI Adaptive Strategy | Min SpO2={a_m['min_spo2']:.1f}% | Mean SpO2={a_m['mean_spo2']:.1f}% | "
            f"Hypoxemia(<90%)={a_m['hypoxemic_hours_lt90']}h | High DP(>14)={a_m['high_dp_hours_gt14']}h"
        )
        print("=" * 84)
        print(f"[INFO] 24h simulation comparison PNG saved to: {target_png.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 24h Fixed vs AI Adaptive ALI simulation comparison.")
    parser.add_argument("--output-png", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--hours", type=int, default=24, help="Simulation duration in hours (default: 24).")
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG resolution (default: 300).")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    args = parser.parse_args()

    exit_code = run_simulation_comparison(
        output_png=args.output_png,
        total_steps=args.hours,
        dpi=args.dpi,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
