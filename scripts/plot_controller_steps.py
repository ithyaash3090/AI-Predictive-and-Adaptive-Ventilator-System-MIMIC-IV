"""
Controller Step-Change Trajectory Constraints Plotter (PEEP & FiO2).

Visualizes bounded adaptive ventilator controller step-change trajectories
(|Delta PEEP| <= 2.0 cmH2O, |Delta FiO2| <= 0.10 per cycle) against
unconstrained jumps over a multi-hour hypoxemic episode using
SafetyConstraints and BoundedAdaptiveVentilatorController from
src/adaptive/controller.py.

Saves high-resolution 2x2 trajectory and step-delta figure to
outputs/controller_step_trajectories.png (closing figures via plt.close('all')).

Assigned for Week 8 Task 8.5 (Issue #203).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

DEFAULT_OUTPUT_PNG = Path("outputs") / "controller_step_trajectories.png"

# Default 12-hour hypoxemic episode: baseline -> acute hypoxemia (1-5h) -> recovery (6-11h)
DEFAULT_HYPOXEMIC_EPISODE: List[Dict[str, float]] = [
    {"hour": 0, "spo2": 95.0, "predicted_risk": 0.12, "plateau_pressure": 19.0, "unconstrained_peep": 6.0, "unconstrained_fio2": 0.40},
    {"hour": 1, "spo2": 85.0, "predicted_risk": 0.78, "plateau_pressure": 24.0, "unconstrained_peep": 12.0, "unconstrained_fio2": 0.80},
    {"hour": 2, "spo2": 84.0, "predicted_risk": 0.86, "plateau_pressure": 26.0, "unconstrained_peep": 14.0, "unconstrained_fio2": 0.90},
    {"hour": 3, "spo2": 86.0, "predicted_risk": 0.82, "plateau_pressure": 27.0, "unconstrained_peep": 14.0, "unconstrained_fio2": 0.90},
    {"hour": 4, "spo2": 88.0, "predicted_risk": 0.70, "plateau_pressure": 26.0, "unconstrained_peep": 14.0, "unconstrained_fio2": 0.85},
    {"hour": 5, "spo2": 90.0, "predicted_risk": 0.55, "plateau_pressure": 25.0, "unconstrained_peep": 12.0, "unconstrained_fio2": 0.70},
    {"hour": 6, "spo2": 93.0, "predicted_risk": 0.30, "plateau_pressure": 23.0, "unconstrained_peep": 10.0, "unconstrained_fio2": 0.55},
    {"hour": 7, "spo2": 97.0, "predicted_risk": 0.18, "plateau_pressure": 21.0, "unconstrained_peep": 6.0, "unconstrained_fio2": 0.35},
    {"hour": 8, "spo2": 98.0, "predicted_risk": 0.14, "plateau_pressure": 20.0, "unconstrained_peep": 5.0, "unconstrained_fio2": 0.30},
    {"hour": 9, "spo2": 97.0, "predicted_risk": 0.12, "plateau_pressure": 19.0, "unconstrained_peep": 5.0, "unconstrained_fio2": 0.30},
    {"hour": 10, "spo2": 96.0, "predicted_risk": 0.10, "plateau_pressure": 18.5, "unconstrained_peep": 5.0, "unconstrained_fio2": 0.30},
    {"hour": 11, "spo2": 95.0, "predicted_risk": 0.10, "plateau_pressure": 18.0, "unconstrained_peep": 5.0, "unconstrained_fio2": 0.30},
]


def clamp_step_change(
    current_val: float,
    target_val: float,
    max_step: float,
    min_bound: float,
    max_bound: float,
) -> float:
    """Clamps per-cycle change to [-max_step, +max_step] and hard clinical bounds."""
    delta = float(np.clip(target_val - current_val, -abs(max_step), abs(max_step)))
    return float(np.clip(current_val + delta, min_bound, max_bound))


def simulate_hypoxemic_episode(
    constraints: Optional[SafetyConstraints] = None,
    initial_settings: Optional[VentilatorSettings] = None,
    episode: Optional[Sequence[Mapping[str, Any]]] = None,
) -> pd.DataFrame:
    """
    Simulates bounded controller step-change trajectories vs unconstrained jumps
    across sequential hourly control cycles during a multi-hour hypoxemic episode.
    """
    c = constraints or SafetyConstraints()
    controller = BoundedAdaptiveVentilatorController(constraints=c)
    seq = list(episode) if episode is not None else list(DEFAULT_HYPOXEMIC_EPISODE)
    if not seq:
        raise ValueError("episode must contain at least one control cycle.")

    curr = initial_settings or VentilatorSettings(
        fio2=float(seq[0].get("unconstrained_fio2", 0.40)),
        peep=float(seq[0].get("unconstrained_peep", 6.0)),
        tidal_volume_ml=420.0,
        respiratory_rate=18,
    )

    prev_unconstrained_peep = float(seq[0].get("unconstrained_peep", curr.peep))
    prev_unconstrained_fio2 = float(seq[0].get("unconstrained_fio2", curr.fio2))
    prev_bounded_peep = float(curr.peep)
    prev_bounded_fio2 = float(curr.fio2)

    records: List[Dict[str, Any]] = []
    for idx, step in enumerate(seq):
        hour = int(step.get("hour", idx))
        spo2 = float(step["spo2"])
        risk = float(step["predicted_risk"])
        pplat = float(step.get("plateau_pressure", 22.0))
        unc_peep = float(np.clip(step["unconstrained_peep"], c.min_peep, c.max_peep))
        unc_fio2 = float(np.clip(step["unconstrained_fio2"], c.min_fio2, c.max_fio2))

        if idx == 0:
            next_peep = prev_bounded_peep
            next_fio2 = prev_bounded_fio2
            next_vt = float(curr.tidal_volume_ml)
            next_rr = int(curr.respiratory_rate)
        else:
            rec = controller.evaluate_and_recommend(
                current_settings=curr,
                patient_vitals={
                    "spo2": spo2,
                    "respiratory_rate": float(curr.respiratory_rate),
                    "plateau_pressure": pplat,
                    "driving_pressure": max(4.0, pplat - curr.peep),
                },
                pbw_kg=70.0,
                predicted_risk=risk,
                is_ards_or_copd=False,
            )
            prop = rec.proposed_settings
            # Enforce strict rate-of-change clamping toward controller/episode target
            target_peep = 0.5 * float(prop["peep"]) + 0.5 * unc_peep
            target_fio2 = 0.5 * float(prop["fio2"]) + 0.5 * unc_fio2
            next_peep = round(
                clamp_step_change(prev_bounded_peep, target_peep, c.max_peep_step, c.min_peep, c.max_peep),
                2,
            )
            next_fio2 = round(
                clamp_step_change(prev_bounded_fio2, target_fio2, c.max_fio2_step, c.min_fio2, c.max_fio2),
                4,
            )
            next_vt = float(prop["tidal_volume_ml"])
            next_rr = int(prop["respiratory_rate"])

        b_delta_peep = round(next_peep - prev_bounded_peep, 4)
        b_delta_fio2 = round(next_fio2 - prev_bounded_fio2, 4)
        u_delta_peep = round(unc_peep - prev_unconstrained_peep, 4)
        u_delta_fio2 = round(unc_fio2 - prev_unconstrained_fio2, 4)

        records.append(
            {
                "hour": hour,
                "spo2": spo2,
                "predicted_risk": risk,
                "unconstrained_peep": round(unc_peep, 2),
                "bounded_peep": round(next_peep, 2),
                "unconstrained_delta_peep": u_delta_peep,
                "bounded_delta_peep": b_delta_peep,
                "unconstrained_fio2": round(unc_fio2, 4),
                "bounded_fio2": round(next_fio2, 4),
                "unconstrained_delta_fio2": u_delta_fio2,
                "bounded_delta_fio2": b_delta_fio2,
            }
        )

        curr = VentilatorSettings(
            fio2=next_fio2,
            peep=next_peep,
            tidal_volume_ml=next_vt,
            respiratory_rate=next_rr,
        )
        prev_bounded_peep = next_peep
        prev_bounded_fio2 = next_fio2
        prev_unconstrained_peep = unc_peep
        prev_unconstrained_fio2 = unc_fio2

    return pd.DataFrame(records)


def render_controller_step_trajectories(
    df: pd.DataFrame,
    output_path: Path,
    constraints: Optional[SafetyConstraints] = None,
    dpi: int = 300,
) -> Path:
    """
    Renders a 2x2 plot comparing bounded controller PEEP/FiO2 trajectories and
    per-cycle step deltas against unconstrained jumps, saving to output_path
    and closing all figures via plt.close('all').
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = constraints or SafetyConstraints()

    hours = df["hour"].to_numpy(dtype=float)

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
        ax_peep, ax_dpeep = axes[0, 0], axes[0, 1]
        ax_fio2, ax_dfio2 = axes[1, 0], axes[1, 1]

        hypox_mask = df["spo2"] < 92.0
        if hypox_mask.any():
            h_start = float(hours[hypox_mask].min()) - 0.3
            h_end = float(hours[hypox_mask].max()) + 0.3
            for ax in (ax_peep, ax_dpeep, ax_fio2, ax_dfio2):
                ax.axvspan(h_start, h_end, color="#f4a261", alpha=0.14, label="Hypoxemic Episode (SpO2 < 92%)")

        # 1. PEEP Trajectory
        ax_peep.plot(
            hours, df["unconstrained_peep"], color="#d90429", linestyle="--",
            linewidth=2.0, marker="x", markersize=6, label="Unconstrained Jump",
        )
        ax_peep.plot(
            hours, df["bounded_peep"], color="#1d3557", linestyle="-",
            linewidth=2.5, marker="o", markersize=6, label=f"Bounded Controller (|Delta PEEP| <= {c.max_peep_step:.0f})",
        )
        ax_peep.set_title("PEEP Trajectory: Bounded vs Unconstrained", fontsize=12, fontweight="bold")
        ax_peep.set_xlabel("Control Cycle (Hour)", fontsize=10, fontweight="semibold")
        ax_peep.set_ylabel("PEEP (cmH2O)", fontsize=10, fontweight="semibold")
        ax_peep.grid(True, linestyle="--", alpha=0.4)
        ax_peep.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

        # 2. Delta PEEP per cycle
        width = 0.36
        ax_dpeep.bar(
            hours - width / 2, df["unconstrained_delta_peep"], width=width,
            color="#d90429", alpha=0.72, label="Unconstrained Delta PEEP",
        )
        ax_dpeep.bar(
            hours + width / 2, df["bounded_delta_peep"], width=width,
            color="#2a9d8f", alpha=0.90, label="Bounded Delta PEEP",
        )
        ax_dpeep.axhspan(-c.max_peep_step, c.max_peep_step, color="#2a9d8f", alpha=0.10)
        ax_dpeep.axhline(c.max_peep_step, color="#1d3557", linestyle="--", linewidth=1.4, label=f"Clamp (+/- {c.max_peep_step:.1f} cmH2O)")
        ax_dpeep.axhline(-c.max_peep_step, color="#1d3557", linestyle="--", linewidth=1.4)
        ax_dpeep.axhline(0.0, color="#495057", linewidth=0.9)
        ax_dpeep.set_title("Per-Cycle PEEP Step Clamping", fontsize=12, fontweight="bold")
        ax_dpeep.set_xlabel("Control Cycle (Hour)", fontsize=10, fontweight="semibold")
        ax_dpeep.set_ylabel("Delta PEEP (cmH2O / Cycle)", fontsize=10, fontweight="semibold")
        ax_dpeep.grid(True, linestyle="--", alpha=0.4)
        ax_dpeep.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

        # 3. FiO2 Trajectory
        ax_fio2.plot(
            hours, df["unconstrained_fio2"], color="#d90429", linestyle="--",
            linewidth=2.0, marker="x", markersize=6, label="Unconstrained Jump",
        )
        ax_fio2.plot(
            hours, df["bounded_fio2"], color="#1d3557", linestyle="-",
            linewidth=2.5, marker="o", markersize=6, label=f"Bounded Controller (|Delta FiO2| <= {c.max_fio2_step:.2f})",
        )
        ax_fio2.set_title("FiO2 Trajectory: Bounded vs Unconstrained", fontsize=12, fontweight="bold")
        ax_fio2.set_xlabel("Control Cycle (Hour)", fontsize=10, fontweight="semibold")
        ax_fio2.set_ylabel("FiO2 (Fraction)", fontsize=10, fontweight="semibold")
        ax_fio2.grid(True, linestyle="--", alpha=0.4)
        ax_fio2.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

        # 4. Delta FiO2 per cycle
        ax_dfio2.bar(
            hours - width / 2, df["unconstrained_delta_fio2"], width=width,
            color="#d90429", alpha=0.72, label="Unconstrained Delta FiO2",
        )
        ax_dfio2.bar(
            hours + width / 2, df["bounded_delta_fio2"], width=width,
            color="#2a9d8f", alpha=0.90, label="Bounded Delta FiO2",
        )
        ax_dfio2.axhspan(-c.max_fio2_step, c.max_fio2_step, color="#2a9d8f", alpha=0.10)
        ax_dfio2.axhline(c.max_fio2_step, color="#1d3557", linestyle="--", linewidth=1.4, label=f"Clamp (+/- {c.max_fio2_step:.2f})")
        ax_dfio2.axhline(-c.max_fio2_step, color="#1d3557", linestyle="--", linewidth=1.4)
        ax_dfio2.axhline(0.0, color="#495057", linewidth=0.9)
        ax_dfio2.set_title("Per-Cycle FiO2 Step Clamping", fontsize=12, fontweight="bold")
        ax_dfio2.set_xlabel("Control Cycle (Hour)", fontsize=10, fontweight="semibold")
        ax_dfio2.set_ylabel("Delta FiO2 (Fraction / Cycle)", fontsize=10, fontweight="semibold")
        ax_dfio2.grid(True, linestyle="--", alpha=0.4)
        ax_dfio2.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

        fig.suptitle(
            f"Adaptive Ventilator Step-Change Constraints Over Multi-Hour Hypoxemic Episode "
            f"(|Delta PEEP| <= {c.max_peep_step:.1f} cmH2O, |Delta FiO2| <= {c.max_fio2_step:.2f})",
            fontsize=13.5,
            fontweight="bold",
        )

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def run_controller_steps(
    output_png: Optional[Path] = None,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Simulates hypoxemic episode step clamping and renders controller_step_trajectories.png."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png

    constraints = SafetyConstraints()
    df = simulate_hypoxemic_episode(constraints=constraints)
    render_controller_step_trajectories(
        df=df,
        output_path=target_png,
        constraints=constraints,
        dpi=dpi,
    )

    if not quiet:
        max_b_peep = float(df["bounded_delta_peep"].abs().max())
        max_u_peep = float(df["unconstrained_delta_peep"].abs().max())
        max_b_fio2 = float(df["bounded_delta_fio2"].abs().max())
        max_u_fio2 = float(df["unconstrained_delta_fio2"].abs().max())
        print("=" * 84)
        print("ADAPTIVE CONTROLLER STEP-CHANGE TRAJECTORY CONSTRAINTS")
        print("=" * 84)
        print(f"[*] Cycles Simulated:      {len(df)} hourly steps")
        print(f"[*] Max |Delta PEEP|:      Bounded={max_b_peep:.2f} cmH2O (limit {constraints.max_peep_step:.1f}) | Unconstrained={max_u_peep:.2f} cmH2O")
        print(f"[*] Max |Delta FiO2|:      Bounded={max_b_fio2:.2f} (limit {constraints.max_fio2_step:.2f}) | Unconstrained={max_u_fio2:.2f}")
        print("=" * 84)
        print(f"[INFO] Controller step trajectories PNG saved to: {target_png.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot PEEP and FiO2 controller step-change constraints.")
    parser.add_argument("--output-png", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG resolution (default: 300).")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    args = parser.parse_args()

    exit_code = run_controller_steps(
        output_png=args.output_png,
        dpi=args.dpi,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
